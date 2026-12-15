import genesis as gs
import torch

from genesis.utils.geom import (
    inv_quat,
    transform_by_quat,
)

# Genesisの初期化
gs.init(backend=gs.gpu)

# 環境数
num_envs = 4

# シーンの作成
scene = gs.Scene(
    sim_options=gs.options.SimOptions(
        dt=0.01,
        substeps=2,
    ),
    show_viewer=False,
)

# 地面の追加
plane = scene.add_entity(
    gs.morphs.Plane()
)

# 四足歩行ロボットの追加
robot = scene.add_entity(
    gs.morphs.URDF(
        file="urdf/go2/urdf/go2.urdf",
        pos=(0.0, 0.0, 0.5),
    )
)

# 並列環境の構築
scene.build(n_envs=num_envs)

# 駆動関節の名前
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

# 関節の自由度インデックスを取得
motor_dofs = [
    robot.get_joint(name).dofs_idx_local[0]
    for name in joint_names
]

# 基準となる関節角度
default_dof_pos = robot.get_dofs_position(
    dofs_idx_local=motor_dofs
).clone()

# テンソルのデバイスを取得
device = default_dof_pos.device

# 世界座標系の重力方向
gravity = torch.tensor(
    [0.0, 0.0, -1.0],
    device=device,
).repeat(num_envs, 1)

# 目標速度
commands = torch.tensor(
    [1.0, 0.0, 0.0],
    device=device,
).repeat(num_envs, 1)

# 前回の行動
last_actions = torch.zeros(
    (num_envs, 12),
    device=device,
)

# シミュレーション
for step in range(200):

    scene.step()

    # 機体の姿勢
    base_quat = robot.get_quat()

    # 逆クォータニオン
    inverse_quat = inv_quat(base_quat)

    # 世界座標系での速度
    base_lin_vel_world = robot.get_vel()
    base_ang_vel_world = robot.get_ang()

    # ロボット座標系への変換
    base_lin_vel = transform_by_quat(
        base_lin_vel_world,
        inverse_quat,
    )

    base_ang_vel = transform_by_quat(
        base_ang_vel_world,
        inverse_quat,
    )

    # 投影重力ベクトル
    projected_gravity = transform_by_quat(
        gravity,
        inverse_quat,
    )

    # 関節角度
    dof_pos = robot.get_dofs_position(
        dofs_idx_local=motor_dofs
    )

    # 関節角速度
    dof_vel = robot.get_dofs_velocity(
        dofs_idx_local=motor_dofs
    )

    # 観測データの生成
    obs = torch.cat(
        [
            base_lin_vel,
            base_ang_vel,
            projected_gravity,
            commands,
            dof_pos - default_dof_pos,
            dof_vel,
            last_actions,
        ],
        dim=1,
    )

    # 観測データの確認
    if step % 50 == 0:

        print(f"\n===== Step {step} =====")

        print("Base Linear Velocity Shape:")
        print(base_lin_vel.shape)

        print("Base Angular Velocity Shape:")
        print(base_ang_vel.shape)

        print("Projected Gravity Shape:")
        print(projected_gravity.shape)

        print("Joint Position Shape:")
        print(dof_pos.shape)

        print("Observation Shape:")
        print(obs.shape)

        print("Projected Gravity (Robot 0):")
        print(projected_gravity[0])

        print("Observation (Robot 0):")
        print(obs[0])