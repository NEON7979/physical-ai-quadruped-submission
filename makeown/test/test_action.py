import genesis as gs
import torch


# Genesisの初期化
gs.init(backend=gs.cuda)


# 設定
num_envs = 4
num_actions = 12
action_scale = 0.25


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
        pos=(0.0, 0.0, 0.5),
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


# 関節のDOFインデックスを取得
motor_dofs = [
    robot.get_joint(name).dof_idx_local
    for name in joint_names
]


# PD制御のゲイン設定
robot.set_dofs_kp(
    [20.0] * num_actions,
    dofs_idx_local=motor_dofs,
)

robot.set_dofs_kv(
    [0.5] * num_actions,
    dofs_idx_local=motor_dofs,
)


# 基準となる関節角度を取得
default_dof_pos = robot.get_dofs_position(
    dofs_idx_local=motor_dofs
).clone()


# 行動テンソルの作成
actions = torch.zeros(
    (num_envs, num_actions),
    device=default_dof_pos.device,
)


# ロボットごとに異なる行動を設定
actions[0, :] = 0.0
actions[1, :] = 1.0
actions[2, :] = -1.0
actions[3, :] = 0.5


# 行動の範囲を制限
actions = torch.clamp(
    actions,
    min=-1.0,
    max=1.0,
)


# 行動から目標関節角度を計算
target_dof_pos = (
    default_dof_pos
    + action_scale * actions
)


# 情報の表示
print("===== Action Information =====")

print("Action Shape:")
print(actions.shape)

print("Actions:")
print(actions)

print("Default Joint Positions:")
print(default_dof_pos)

print("Target Joint Positions:")
print(target_dof_pos)

print("Target Position Shape:")
print(target_dof_pos.shape)


# シミュレーションループ
for step in range(1000):

    # 目標関節角度をPD制御に渡す
    robot.control_dofs_position(
        target_dof_pos,
        dofs_idx_local=motor_dofs,
    )

    # 物理シミュレーションを進める
    scene.step()

    # 100ステップごとに情報を表示
    if step % 100 == 0:

        current_dof_pos = robot.get_dofs_position(
            dofs_idx_local=motor_dofs
        )

        print(f"\n===== Step {step} =====")

        print("Target Position (Robot 1):")
        print(target_dof_pos[1])

        print("Current Position (Robot 1):")
        print(current_dof_pos[1])