import genesis as gs
import torch

from genesis.utils.geom import inv_quat, transform_by_quat


# ==============================
# 1. Genesisの初期化
# ==============================

gs.init(backend=gs.cuda)

num_envs = 4
dt = 0.01


# ==============================
# 2. シーンの作成
# ==============================

scene = gs.Scene(
    sim_options=gs.options.SimOptions(
        dt=dt,
        substeps=2
    ),
    show_viewer=True,
    show_FPS=False
)


# ==============================
# 3. 地面とロボットの追加
# ==============================

plane = scene.add_entity(
    gs.morphs.Plane()
)

robot = scene.add_entity(
    gs.morphs.URDF(
        file="urdf/go2/urdf/go2.urdf",
        pos=(0.0, 0.0, 0.5)
    )
)


# ==============================
# 4. 並列環境の構築
# ==============================

scene.build(
    n_envs=num_envs,
    env_spacing=(2.0, 2.0)
)


# ==============================
# 5. 初期状態の保存
# ==============================

initial_qpos = robot.get_qpos().clone()

# 動作確認のため初期高さを変える
initial_qpos[:, 2] = torch.tensor(
    [0.5, 0.6, 0.7, 0.8],
    device=gs.device
)

robot.set_qpos(initial_qpos)

initial_dofs_velocity = torch.zeros(
    (num_envs, robot.n_dofs),
    device=gs.device
)


# ==============================
# 6. エピソード情報
# ==============================

episode_length = torch.zeros(
    num_envs,
    dtype=torch.long,
    device=gs.device
)

reset_count = torch.zeros(
    num_envs,
    dtype=torch.long,
    device=gs.device
)

last_actions = torch.zeros(
    (num_envs, 12),
    device=gs.device
)


# ==============================
# 7. 終了条件の設定
# ==============================

min_base_height = 0.15
max_tilt_gravity_z = -0.5

max_episode_time = 20.0
max_episode_length = int(max_episode_time / dt)

gravity = torch.tensor(
    [0.0, 0.0, -1.0],
    device=gs.device
).repeat(num_envs, 1)


# ==============================
# 8. リセット関数
# ==============================

def reset_envs(env_ids):

    # リセット対象が存在しない場合
    if env_ids.numel() == 0:
        return

    # 位置・姿勢・関節角度の初期化
    robot.set_qpos(
        initial_qpos[env_ids],
        envs_idx=env_ids
    )

    # 胴体と関節の速度の初期化
    robot.set_dofs_velocity(
        initial_dofs_velocity[env_ids],
        envs_idx=env_ids
    )

    # エピソードの経過ステップ数を初期化
    episode_length[env_ids] = 0

    # 前回の行動を初期化
    last_actions[env_ids] = 0.0

    # リセット回数を記録
    reset_count[env_ids] += 1


# ==============================
# 9. シミュレーションループ
# ==============================

for step in range(1000):

    scene.step()

    episode_length += 1

    # ロボットの状態を取得
    base_pos = robot.get_pos()
    base_quat = robot.get_quat()

    base_height = base_pos[:, 2]

    projected_gravity = transform_by_quat(
        gravity,
        inv_quat(base_quat)
    )

    # 終了条件の判定
    height_termination = (
        base_height < min_base_height
    )

    orientation_termination = (
        projected_gravity[:, 2] > max_tilt_gravity_z
    )

    timeout = (
        episode_length >= max_episode_length
    )

    terminated = (
        height_termination |
        orientation_termination
    )

    truncated = timeout

    done = terminated | truncated

    # リセット対象の取得
    reset_env_ids = torch.nonzero(
        done,
        as_tuple=False
    ).flatten()

    # リセット処理
    if reset_env_ids.numel() > 0:

        print(f"\n===== Reset at Step {step} =====")

        print("Reset Environment IDs:")
        print(reset_env_ids)

        print("Base Height Before Reset:")
        print(base_height[reset_env_ids])

        reset_envs(reset_env_ids)

        print("Base Height After Reset:")
        print(robot.get_pos()[reset_env_ids, 2])

    # 定期的に状態を表示
    if step % 100 == 0:

        print(f"\n===== Step {step} =====")

        print("Episode Length:")
        print(episode_length)

        print("Reset Count:")
        print(reset_count)