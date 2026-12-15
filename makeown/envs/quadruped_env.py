import torch
import genesis as gs

from genesis.utils.geom import (
    inv_quat,
    transform_by_quat,
)


class QuadrupedEnv:

    def __init__(
        self,
        num_envs=4,
        device="cuda:0",
        dt=0.01,
        show_viewer=True,
        record_video=False,
        video_resolution=(1280, 720),
        video_camera_offset=(2.0, 3.0, 1.5),
    ):
        # 環境の基本設定
        self.num_envs = num_envs
        self.device = torch.device(device)
        self.dt = dt
        self.show_viewer = show_viewer

        # 観測と行動の次元
        self.num_obs = 48
        self.num_actions = 12

        # 観測バッファ
        self.obs_buf = torch.zeros(
            (self.num_envs, self.num_obs),
            device=self.device,
        )

        # リセット直前の観測バッファ
        self.final_obs_buf = torch.zeros(
            (self.num_envs, self.num_obs),
            device=self.device,
        )

        # リセット直前の胴体位置
        self.final_base_pos = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        # 転倒などによる終了状態
        self.terminated_buf = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # 行動バッファ
        self.actions = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
        )

        # 報酬バッファ
        self.reward_buf = torch.zeros(
            self.num_envs,
            device=self.device,
        )

        # 終了状態バッファ
        self.reset_buf = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # エピソード長バッファ
        self.episode_length_buf = torch.zeros(
            self.num_envs,
            dtype=torch.long,
            device=self.device,
        )

        # 行動に関する設定
        self.action_scale = 0.35
        self.clip_actions = 1.0

        # 報酬に関する設定
        self.tracking_sigma = 0.5
        self.target_base_height = 0.30

        self.reward_scales = {
            "tracking_lin_vel": 2.0,
            "tracking_ang_vel": 0.5,
            "orientation": -2.0,
            "vertical_velocity": -0.5,
            "action_rate": -0.01,
            "termination": -5.0,
            "base_height": -20.0,
            "feet_air_time": 1.0,
        }

        # Foot Air Timeに関する設定
        self.foot_contact_threshold = 1.0
        self.target_air_time = 0.2

        # 終了条件に関する設定
        self.min_base_height = 0.15
        self.max_tilt_gravity_z = -0.5

        # 動画保存に関する設定
        self.record_video = record_video
        self.video_resolution = video_resolution
        self.video_camera_offset = video_camera_offset

        # 録画用カメラ
        self.video_camera = None

        # エピソードの最大時間
        self.max_episode_length_s = 20.0

        # エピソードの最大ステップ数
        self.max_episode_length = int(
            self.max_episode_length_s / self.dt
        )

        # 制限時間による終了状態
        self.time_out_buf = torch.zeros(
            self.num_envs,
            dtype=torch.bool,
            device=self.device,
        )

        # 胴体の初期位置
        self.base_init_pos = torch.tensor(
            [0.0, 0.0, 0.5],
            device=self.device,
        )

        # 胴体の初期姿勢
        self.base_init_quat = torch.tensor(
            [1.0, 0.0, 0.0, 0.0],
            device=self.device,
        )

        # シミュレーション環境の構築
        self._build_scene()

        # モーターの設定
        self._setup_motors()

        # 足先に対応するリンクの設定
        self._setup_feet()
        

        # 状態バッファの初期化
        self._init_state_buffers()

        # 目標関節角度バッファの初期化
        self.target_dof_pos = self.default_dof_pos.repeat(
            self.num_envs, 1
        )

        # すべての環境を初期化
        self.reset()


    def _build_scene(self):

        # シーンの生成
        self.scene = gs.Scene(
            sim_options=gs.options.SimOptions(
                dt=self.dt,
                substeps=2,
            ),
            viewer_options=gs.options.ViewerOptions(
                camera_pos=(3.0, 3.0, 2.5),
                camera_lookat=(0.0, 0.0, 0.3),
                refresh_rate=60,
            ),
            show_viewer=self.show_viewer,
            show_FPS=False,
        )

        # 地面の生成
        self.plane = self.scene.add_entity(
            gs.morphs.Plane()
        )

        # 四足歩行ロボットの生成
        self.robot = self.scene.add_entity(
            gs.morphs.URDF(
                file="urdf/go2/urdf/go2.urdf",
                pos=(0.0, 0.0, 0.5),
            )
        )

        # 録画用カメラの生成
        if self.record_video:

            self.video_camera = self.scene.add_camera(
                res=self.video_resolution,
                pos=self.video_camera_offset,
                lookat=(0.0, 0.0, 0.3),
                fov=35,
                GUI=False,
                env_idx=0,
            )

         # 並列環境の構築
        self.scene.build(
            n_envs=self.num_envs,
            env_spacing=(2.0, 2.0),
        )

        # 録画用カメラの追従設定
        if self.video_camera is not None:

            self.video_camera.follow_entity(
                self.robot,
                fixed_axis=(
                    None,
                    None,
                    self.video_camera_offset[2],
                ),
                smoothing=None,
                fix_orientation=False,
            )


    # Viewerカメラをロボットに追従させる
    def _update_camera(self):

        # Viewerを使用していない場合は処理しない
        if not self.show_viewer or self.num_envs != 1:
            return

        # ロボットの現在位置を取得
        x, y, z = self.base_pos[0].detach().cpu().tolist()

        # カメラの位置と注視点を更新
        self.scene.viewer.set_camera_pose(
            pos=(x + 3.0, y + 3.0, 1.5),
            lookat=(x, y, 0.3),
        )

    def _setup_motors(self):

        # 制御対象の関節名
        self.motor_names = [
            "FL_hip_joint",
            "FL_thigh_joint",
            "FL_calf_joint",

            "FR_hip_joint",
            "FR_thigh_joint",
            "FR_calf_joint",

            "RL_hip_joint",
            "RL_thigh_joint",
            "RL_calf_joint",

            "RR_hip_joint",
            "RR_thigh_joint",
            "RR_calf_joint",
        ]

        # 関節の自由度インデックスを取得
        self.motor_dof_indices = [
            self.robot.get_joint(name).dofs_idx_local[0]
            for name in self.motor_names
        ]

        # PDゲインの初期設定
        self.set_pd_gains(
            kp=60.0,
            kd=2.0,
        )

        # 基準関節角度の設定
        self.default_dof_pos = torch.tensor(
            [
                0.0, 0.8, -1.5,  # FL
                0.0, 0.8, -1.5,  # FR
                0.0, 0.8, -1.5,  # RL
                0.0, 0.8, -1.5,  # RR
            ],
            device=self.device,
        )

    # PDゲインを設定する
    def set_pd_gains(self, kp, kd):

        # PDゲインの保存
        self.kp = float(kp)
        self.kd = float(kd)

        # 比例ゲインの設定
        self.robot.set_dofs_kp(
            [self.kp] * self.num_actions,
            self.motor_dof_indices,
        )

        # 微分ゲインの設定
        self.robot.set_dofs_kv(
            [self.kd] * self.num_actions,
            self.motor_dof_indices,
        )

    # 足先に対応するリンクを設定する
    def _setup_feet(self):

        self.foot_link_names = [
            "FL_calf",
            "FR_calf",
            "RL_calf",
            "RR_calf",
        ]

        self.foot_link_indices = [
            self.robot.get_link(name).idx_local
            for name in self.foot_link_names
        ]

        self.num_feet = len(self.foot_link_indices)


    def _init_state_buffers(self):

        # 胴体の位置
        self.base_pos = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        # 胴体の姿勢
        self.base_quat = torch.zeros(
            (self.num_envs, 4),
            device=self.device,
        )

        # 胴体の並進速度
        self.base_lin_vel = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        # 胴体の角速度
        self.base_ang_vel = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        # ワールド座標系の重力方向
        self.gravity_vec = torch.tensor(
            [0.0, 0.0, -1.0],
            device=self.device,
        ).repeat(self.num_envs, 1)

        # 投影重力ベクトル
        self.projected_gravity = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        # 目標速度コマンド
        self.commands = torch.zeros(
            (self.num_envs, 3),
            device=self.device,
        )

        # 前方への目標速度を1.0 m/sに設定
        self.commands[:, 0] = 1.0

        # 関節位置
        self.dof_pos = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
        )

        # 関節速度
        self.dof_vel = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
        )

        # 前回の行動
        self.last_actions = torch.zeros(
            (self.num_envs, self.num_actions),
            device=self.device,
        )

        # 各脚の滞空時間
        self.feet_air_time = torch.zeros(
            (self.num_envs, self.num_feet),
            device=self.device,
        )

        # 現在の接地状態
        self.foot_contacts = torch.zeros(
            (self.num_envs, self.num_feet),
            dtype=torch.bool,
            device=self.device,
        )

        # 前回の接地状態
        self.last_foot_contacts = torch.zeros_like(
            self.foot_contacts
        )

        # フィルタ適用後の接地状態
        self.filtered_foot_contacts = torch.zeros_like(
            self.foot_contacts
        )

        # 再接地した脚
        self.first_contacts = torch.zeros_like(
            self.foot_contacts
        )

        # 一度でも接地した脚
        self.has_contacted = torch.zeros_like(
            self.foot_contacts
        )

        # Foot Air Time報酬
        self.feet_air_time_reward = torch.zeros(
            self.num_envs,
            device=self.device,
        )


    def _update_states(self):

        # 胴体の位置と姿勢
        self.base_pos[:] = self.robot.get_pos()
        self.base_quat[:] = self.robot.get_quat()

        # 逆クォータニオンの計算
        inv_base_quat = inv_quat(self.base_quat)

        # 並進速度をロボット座標系に変換
        self.base_lin_vel[:] = transform_by_quat(
            self.robot.get_vel(),
            inv_base_quat,
        )

        # 角速度をロボット座標系に変換
        self.base_ang_vel[:] = transform_by_quat(
            self.robot.get_ang(),
            inv_base_quat,
        )

        # 投影重力ベクトルの計算
        self.projected_gravity[:] = transform_by_quat(
            self.gravity_vec,
            inv_base_quat,
        )

        # 関節位置の取得
        self.dof_pos[:] = self.robot.get_dofs_position(
            self.motor_dof_indices
        )

        # 関節速度の取得
        self.dof_vel[:] = self.robot.get_dofs_velocity(
            self.motor_dof_indices
        )

    # 各脚の接地状態と滞空時間を更新する
    def _update_foot_states(self):

        # 全リンクの接触力を取得
        all_contact_force = (
            self.robot.get_links_net_contact_force()
        )

        # 足先に対応するリンクの接触力
        foot_contact_force = (
            all_contact_force[:, self.foot_link_indices, :]
        )

        # 接触力の大きさ
        contact_force_norm = torch.norm(
            foot_contact_force,
            dim=-1,
        )

        # 現在の接地状態
        self.foot_contacts[:] = (
            contact_force_norm > self.foot_contact_threshold
        )

        # 一時的な接触判定の途切れを抑制
        self.filtered_foot_contacts[:] = (
            self.foot_contacts | self.last_foot_contacts
        )

        # 滞空時間を加算
        self.feet_air_time += self.dt

        # 再接地した脚を判定
        self.first_contacts[:] = (
            (self.feet_air_time > self.dt)
            & self.filtered_foot_contacts
            & self.has_contacted
        )

        # 再接地した脚に対する報酬
        air_time_reward = torch.sum(
            (self.feet_air_time - self.target_air_time)
            * self.first_contacts.float(),
            dim=1,
        )

        # 移動指令がある場合のみ報酬を与える
        moving = (
            torch.norm(
                self.commands[:, :2],
                dim=1,
            ) > 0.1
        )

        self.feet_air_time_reward[:] = (
            air_time_reward * moving.float()
        )

        # 一度でも接地した脚を記録
        self.has_contacted |= self.foot_contacts

        # 接地した脚の滞空時間をリセット
        self.feet_air_time.masked_fill_(
            self.filtered_foot_contacts,
            0.0,
        )

        # 次回の接地判定に備えて保存
        self.last_foot_contacts.copy_(
            self.foot_contacts
        )


    # 行動の適用
    def _apply_actions(self, actions):

        # 行動の範囲を制限
        self.actions[:] = torch.clamp(
            actions,
            -self.clip_actions,
            self.clip_actions,
        )

        # 行動を目標関節角度に変換
        self.target_dof_pos = (
            self.default_dof_pos
            + self.action_scale * self.actions
        )

        # PD制御による関節の位置制御
        self.robot.control_dofs_position(
            self.target_dof_pos,
            dofs_idx_local=self.motor_dof_indices,
        )


    def _compute_observations(self):

        # 各状態を結合して観測ベクトルを生成
        self.obs_buf[:] = torch.cat(
            [
                self.base_lin_vel,
                self.base_ang_vel,
                self.projected_gravity,
                self.commands,
                self.dof_pos,
                self.dof_vel,
                self.last_actions,
            ],
            dim=1,
        )

    # 報酬の計算
    def _compute_rewards(self):

        # 目標並進速度との二乗誤差
        lin_vel_error = torch.sum(
            (self.commands[:, :2]
            - self.base_lin_vel[:, :2]) ** 2,
            dim=1,
        )

        # 並進速度追従報酬
        tracking_lin_vel = torch.exp(
            -lin_vel_error / self.tracking_sigma
        )

        # 目標旋回速度との二乗誤差
        ang_vel_error = (
            self.commands[:, 2]
            - self.base_ang_vel[:, 2]
        ) ** 2

        # 旋回速度追従報酬
        tracking_ang_vel = torch.exp(
            -ang_vel_error / self.tracking_sigma
        )

        # 姿勢ペナルティ
        orientation = torch.sum(
            self.projected_gravity[:, :2] ** 2,
            dim=1,
        )

        # 垂直速度ペナルティ
        vertical_velocity = (
            self.base_lin_vel[:, 2] ** 2
        )

        # 行動変化ペナルティ
        action_rate = torch.sum(
            (self.actions - self.last_actions) ** 2,
            dim=1,
        )

        # 転倒ペナルティ
        termination = self.terminated_buf.float()

        # 胴体高さペナルティ
        base_height = (
            self.base_pos[:, 2]
            - self.target_base_height
        ) ** 2

        # 各報酬項目を保存
        self.reward_terms = {
            "tracking_lin_vel": tracking_lin_vel,
            "tracking_ang_vel": tracking_ang_vel,
            "orientation": orientation,
            "vertical_velocity": vertical_velocity,
            "action_rate": action_rate,
            "termination": termination,
            "base_height": base_height,
            "feet_air_time": self.feet_air_time_reward.clone(),
        }

        # 報酬バッファを初期化
        self.reward_buf.zero_()

        # 各報酬に重みを掛けて合計
        for name, reward in self.reward_terms.items():

            self.reward_buf += (
                self.reward_scales[name] * reward
            )

    # エピソードの終了条件を判定
    def _check_termination(self):

        # 胴体の高さによる終了判定
        low_base_height = (
            self.base_pos[:, 2] < self.min_base_height
        )

        # 胴体の傾きによる終了判定
        excessive_tilt = (
            self.projected_gravity[:, 2]
            > self.max_tilt_gravity_z
        )

        # 制限時間による終了判定
        self.time_out_buf[:] = (
            self.episode_length_buf
            >= self.max_episode_length
        )

        # 転倒などによる終了状態を記録
        self.terminated_buf[:] = low_base_height | excessive_tilt

        # いずれかの終了条件を満たした環境を記録
        self.reset_buf[:] = (
            self.terminated_buf | self.time_out_buf
        )

        # 各終了条件の判定結果を保存
        self.termination_terms = {
            "low_base_height": low_base_height,
            "excessive_tilt": excessive_tilt,
            "time_out": self.time_out_buf,
        }

    # 指定された環境を初期状態に戻す
    def _reset_idx(self, env_ids):

        # リセット対象が存在しない場合は処理を終了
        if env_ids.numel() == 0:
            return

        # リセット対象の環境数
        num_reset = env_ids.numel()

        # 胴体の初期位置を生成
        base_pos = self.base_init_pos.repeat(
            num_reset, 1
        )

        # 胴体の初期姿勢を生成
        base_quat = self.base_init_quat.repeat(
            num_reset, 1
        )

        # 初期関節角度を生成
        dof_pos = self.default_dof_pos.repeat(
            num_reset, 1
        )

        # 胴体の位置を初期化
        self.robot.set_pos(
            base_pos,
            envs_idx=env_ids,
        )

        # 胴体の姿勢を初期化
        self.robot.set_quat(
            base_quat,
            envs_idx=env_ids,
        )

        # 関節角度を初期化
        self.robot.set_dofs_position(
            dof_pos,
            dofs_idx_local=self.motor_dof_indices,
            envs_idx=env_ids,
        )

        # すべての自由度の速度を初期化
        self.robot.zero_all_dofs_velocity(
            envs_idx=env_ids,
        )

        # モーターの目標関節角度を初期化
        self.robot.control_dofs_position(
            dof_pos,
            dofs_idx_local=self.motor_dof_indices,
            envs_idx=env_ids,
        )

        # 目標関節角度バッファを初期化
        self.target_dof_pos[env_ids] = dof_pos

        # 行動バッファを初期化
        self.actions[env_ids] = 0.0
        self.last_actions[env_ids] = 0.0

        # エピソード長を初期化
        self.episode_length_buf[env_ids] = 0

        # 足先の状態を初期化
        self.feet_air_time[env_ids] = 0.0
        self.foot_contacts[env_ids] = False
        self.last_foot_contacts[env_ids] = False
        self.filtered_foot_contacts[env_ids] = False
        self.first_contacts[env_ids] = False
        self.has_contacted[env_ids] = False
        self.feet_air_time_reward[env_ids] = 0.0


    # すべての環境を初期状態に戻す
    def reset(self):

        # すべての環境のインデックスを生成
        env_ids = torch.arange(
            self.num_envs,
            device=self.device,
        )

        # すべての環境をリセット
        self._reset_idx(env_ids)

        # 終了状態と報酬を初期化
        self.reset_buf.zero_()
        self.time_out_buf.zero_()
        self.terminated_buf.zero_()
        self.reward_buf.zero_()
        self.final_obs_buf.zero_()
        self.final_base_pos.zero_()

        # ロボットの状態を更新
        self._update_states()


        # 観測データを生成
        self._compute_observations()

        return self.obs_buf


    # 環境を1ステップ進める
    def step(self, actions):

        # 行動をロボットに適用
        self._apply_actions(actions)

        # 物理シミュレーションを進める
        self.scene.step()

        # エピソード長を更新
        self.episode_length_buf += 1

        # ロボットの状態を更新
        self._update_states()

        # 足先の状態と滞空時間を更新
        self._update_foot_states()

        # 終了条件を判定
        self._check_termination()

        # 報酬を計算
        self._compute_rewards()

        # 適用した行動を保存
        self.last_actions.copy_(self.actions)

        # リセット前の観測を生成して保存
        self._compute_observations()
        self.final_obs_buf.copy_(self.obs_buf)

        # リセット前の胴体位置を保存
        self.final_base_pos.copy_(self.base_pos)

        # 終了した環境のインデックスを取得
        reset_env_ids = self.reset_buf.nonzero(
            as_tuple=False
        ).flatten()

        # 終了した環境をリセット
        self._reset_idx(reset_env_ids)

        # リセットした環境の状態と観測を更新
        if reset_env_ids.numel() > 0:
            self._update_states()
            self._compute_observations()

        # Viewerカメラを更新
        self._update_camera()

        # 観測、報酬、終了状態を返す
        return (
            self.obs_buf,
            self.reward_buf,
            self.reset_buf,
        )


# 動作確認
if __name__ == "__main__":

    gs.init(backend=gs.cuda)

    env = QuadrupedEnv(num_envs=4)

    print("===== Environment Information =====")
    print("Number of Environments:", env.num_envs)
    print("Observation Dimension:", env.num_obs)
    print("Action Dimension:", env.num_actions)

    # テスト用の行動データ
    actions = torch.zeros(
        (env.num_envs, env.num_actions),
        device=env.device,
    )

    # 環境ごとに異なる行動を設定
    actions[0, :] = 0.0
    actions[1, :] = 0.5
    actions[2, :] = -0.5
    actions[3, :] = 2.0

    # シミュレーションループ
    for i in range(500):

        # 250ステップ目で行動を反転
        if i == 250:
            actions = -actions

        # 観測と報酬を取得
        observations, rewards, dones = env.step(actions)

        if i % 100 == 0 or i in (1, 249, 250, 251):

            print(f"\n===== Step {i} =====")

            print("Base Linear Velocity:")
            print(env.base_lin_vel)

            print("Reward Terms:")

            for name, reward in env.reward_terms.items():
                print(f"{name}:")
                print(reward)

            print("Total Reward:")
            print(rewards)

            print("Reward Shape:")
            print(rewards.shape)

            print("All Rewards Finite:")
            print(torch.isfinite(rewards).all().item())