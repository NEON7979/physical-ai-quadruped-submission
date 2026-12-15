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
# 5. 終了条件の設定
# ==============================

min_base_height = 0.15
max_tilt_gravity_z = -0.5

max_episode_time = 20.0

max_episode_length = int(
    max_episode_time / dt
)

episode_length = torch.zeros(
    num_envs,
    dtype=torch.long,
    device=gs.device
)


# ==============================
# 6. 世界座標系の重力方向
# ==============================

gravity = torch.tensor(
    [0.0, 0.0, -1.0],
    device=gs.device
).repeat(num_envs, 1)


# ==============================
# 7. シミュレーションループ
# ==============================

for step in range(2100):

    scene.step()

    episode_length += 1

    # 胴体の状態を取得
    base_pos = robot.get_pos()
    base_quat = robot.get_quat()

    # 胴体の高さ
    base_height = base_pos[:, 2]

    # ロボット座標系の重力方向
    projected_gravity = transform_by_quat(
        gravity,
        inv_quat(base_quat)
    )

    # 高さによる終了判定
    height_termination = (
        base_height < min_base_height
    )

    # 傾きによる終了判定
    orientation_termination = (
        projected_gravity[:, 2] > max_tilt_gravity_z
    )

    # 制限時間による終了判定
    timeout = (
        episode_length >= max_episode_length
    )

    # Termination
    terminated = (
        height_termination |
        orientation_termination
    )

    # Truncation
    truncated = timeout

    # 最終的な終了判定
    done = terminated | truncated

    # 結果の表示
    if step % 100 == 0 or step == 1999:

        print(f"\n===== Step {step} =====")

        print("Base Height:")
        print(base_height)

        print("Projected Gravity Z:")
        print(projected_gravity[:, 2])

        print("Height Termination:")
        print(height_termination)

        print("Orientation Termination:")
        print(orientation_termination)

        print("Timeout:")
        print(timeout)

        print("Terminated:")
        print(terminated)

        print("Truncated:")
        print(truncated)

        print("Done:")
        print(done)