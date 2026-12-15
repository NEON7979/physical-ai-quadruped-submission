import genesis as gs
import torch

from genesis.utils.geom import (
    inv_quat,
    transform_by_quat,
)


# Genesisの初期化
gs.init(backend=gs.cuda)


# 設定
num_envs = 4
num_actions = 12
action_scale = 0.25
tracking_sigma = 0.25


# シーンの作成
scene = gs.Scene(
    sim_options=gs.options.SimOptions(
        dt=0.01,
        substeps=4,
    ),
    show_viewer=True,
    show_FPS=False
)


# 地面の追加
scene.add_entity(
    gs.morphs.Plane()
)


# ロボットの追加
robot = scene.add_entity(
    gs.morphs.URDF(
        file="urdf/go2/urdf/go2.urdf",
        pos=(0.0, 0.0, 0.35),
    )
)


# 並列環境の構築
scene.build(
    n_envs=num_envs,
    env_spacing=(2.0, 2.0),
)


# 制御対象の関節名
joint_names = [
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


# DOFインデックスの取得
motor_dofs = [
    robot.get_joint(name).dof_idx_local
    for name in joint_names
]


# 使用デバイスの取得
device = robot.get_dofs_position(
    dofs_idx_local=motor_dofs
).device


# 基準関節角度
default_dof_pos = torch.tensor(
    [
        0.0, 0.8, -1.5,
        0.0, 0.8, -1.5,
        0.0, 0.8, -1.5,
        0.0, 0.8, -1.5,
    ],
    device=device,
    dtype=torch.float32,
)


# 4台分の基準関節角度を生成
default_dof_pos = default_dof_pos.repeat(
    num_envs, 1
)


# 初期関節角度を設定
robot.set_dofs_position(
    default_dof_pos,
    dofs_idx_local=motor_dofs,
)


# PD制御のゲイン設定
robot.set_dofs_kp(
    [20.0] * num_actions,
    dofs_idx_local=motor_dofs,
)

robot.set_dofs_kv(
    [0.5] * num_actions,
    dofs_idx_local=motor_dofs,
)


# 目標速度
commands = torch.tensor(
    [
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
        [1.0, 0.0, 0.0],
    ],
    device=device,
)


# 世界座標系での重力方向
gravity_vec = torch.tensor(
    [0.0, 0.0, -1.0],
    device=device,
).repeat(num_envs, 1)


# 現在の行動
actions = torch.zeros(
    (num_envs, num_actions),
    device=device,
)


# 前回の行動
last_actions = torch.zeros_like(actions)


# シミュレーションループ
for step in range(1000):

    # 今回の行動を保存
    last_actions = actions.clone()

    # 50ステップごとに行動を変更
    if step % 50 == 0:

        actions = (
            torch.rand(
                (num_envs, num_actions),
                device=device,
            ) * 2.0 - 1.0
        )

        # Robot 0は基準姿勢を維持
        actions[0, :] = 0.0


    # 行動の範囲を制限
    actions = torch.clamp(
        actions,
        min=-1.0,
        max=1.0,
    )


    # 目標関節角度を計算
    target_dof_pos = (
        default_dof_pos
        + action_scale * actions
    )


    # PD制御
    robot.control_dofs_position(
        target_dof_pos,
        dofs_idx_local=motor_dofs,
    )


    # 物理シミュレーション
    scene.step()


    # ==========================
    # ロボットの状態取得
    # ==========================

    base_quat = robot.get_quat()

    base_lin_vel_world = robot.get_vel()

    base_quat_inv = inv_quat(base_quat)


    # ロボット座標系に変換
    base_lin_vel = transform_by_quat(
        base_lin_vel_world,
        base_quat_inv,
    )


    # Projected Gravity
    projected_gravity = transform_by_quat(
        gravity_vec,
        base_quat_inv,
    )


    # 関節速度
    dof_vel = robot.get_dofs_velocity(
        dofs_idx_local=motor_dofs,
    )


    # 関節の制御力（回転関節ではトルク）
    dof_force = robot.get_dofs_control_force(
        dofs_idx_local=motor_dofs,
    )


    # ==========================
    # 報酬の計算
    # ==========================

    # 1. 速度追従報酬
    velocity_error = torch.sum(
        (
            commands[:, :2]
            - base_lin_vel[:, :2]
        ) ** 2,
        dim=1,
    )

    reward_tracking = torch.exp(
        -velocity_error / tracking_sigma
    )


    # 2. 姿勢ペナルティ
    penalty_orientation = torch.sum(
        projected_gravity[:, :2] ** 2,
        dim=1,
    )


    # 3. 鉛直速度ペナルティ
    penalty_vertical = (
        base_lin_vel[:, 2] ** 2
    )


    # 4. 関節速度ペナルティ
    penalty_joint_vel = torch.sum(
        dof_vel ** 2,
        dim=1,
    )


    # 5. 行動変化ペナルティ
    penalty_action_rate = torch.sum(
        (actions - last_actions) ** 2,
        dim=1,
    )


    # 6. トルクペナルティ
    penalty_torque = torch.sum(
        dof_force ** 2,
        dim=1,
    )


    # 最終的な報酬
    reward = (
        1.0 * reward_tracking
        - 0.5 * penalty_orientation
        - 0.2 * penalty_vertical
        - 0.001 * penalty_joint_vel
        - 0.01 * penalty_action_rate
        - 0.0001 * penalty_torque
    )


    # ==========================
    # 情報の表示
    # ==========================

    if step % 100 == 0:

        print(f"\n===== Step {step} =====")

        print("Base Linear Velocity:")
        print(base_lin_vel)

        print("Tracking Reward:")
        print(reward_tracking)

        print("Orientation Penalty:")
        print(penalty_orientation)

        print("Vertical Velocity Penalty:")
        print(penalty_vertical)

        print("Joint Velocity Penalty:")
        print(penalty_joint_vel)

        print("Action Rate Penalty:")
        print(penalty_action_rate)

        print("Torque Penalty:")
        print(penalty_torque)

        print("Total Reward:")
        print(reward)

        print("Reward Shape:")
        print(reward.shape)