import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


# Genesisの初期化
gs.init(backend=gs.cuda)


# 強化学習環境の生成
env = QuadrupedEnv(
    num_envs=4,
    show_viewer=True,
)


print("===== Initial State =====")

print("Base Position:")
print(env.base_pos)

print("Joint Position:")
print(env.dof_pos)

print("Episode Length:")
print(env.episode_length_buf)


# 行動データの生成
actions = torch.zeros(
    (env.num_envs, env.num_actions),
    device=env.device,
)


# 環境ごとに異なる行動を設定
actions[0, :] = 0.0
actions[1, :] = 0.5
actions[2, :] = -0.5
actions[3, :] = 1.0


# シミュレーションを進める
for i in range(20):
    observations, rewards, dones = env.step(actions)


# 個別リセットの確認
print("\n===== Individual Reset Test =====")

print("Base Position Before Reset:")
print(env.base_pos)

print("Episode Length Before Reset:")
print(env.episode_length_buf)


# リセット前の状態を保存
base_pos_before = env.base_pos.clone()
episode_length_before = env.episode_length_buf.clone()


# 環境1と環境3をリセット
reset_ids = torch.tensor(
    [1, 3],
    device=env.device,
)

env._reset_idx(reset_ids)
env._update_states()


print("Reset Environment IDs:")
print(reset_ids)

print("Base Position After Reset:")
print(env.base_pos)

print("Joint Position After Reset:")
print(env.dof_pos[reset_ids])

print("Base Linear Velocity After Reset:")
print(env.base_lin_vel[reset_ids])

print("Base Angular Velocity After Reset:")
print(env.base_ang_vel[reset_ids])

print("Joint Velocity After Reset:")
print(env.dof_vel[reset_ids])

print("Episode Length After Reset:")
print(env.episode_length_buf)


# リセット対象外の環境を取得
keep_ids = torch.tensor(
    [0, 2],
    device=env.device,
)


# リセット対象外の位置が変化していないか確認
print("Other Positions Unchanged:")
print(
    torch.allclose(
        env.base_pos[keep_ids],
        base_pos_before[keep_ids],
    )
)


# リセット対象外のエピソード長を確認
print("Other Episode Lengths Unchanged:")
print(
    torch.equal(
        env.episode_length_buf[keep_ids],
        episode_length_before[keep_ids],
    )
)


# 自動リセットの確認
print("\n===== Automatic Reset Test =====")


# 環境0と環境2を制限時間の直前に設定
env.episode_length_buf[0] = (
    env.max_episode_length - 1
)

env.episode_length_buf[2] = (
    env.max_episode_length - 1
)


print("Episode Length Before Step:")
print(env.episode_length_buf)


# 1ステップ進める
observations, rewards, dones = env.step(actions)


print("Done:")
print(dones)

print("Time Out:")
print(env.time_out_buf)

print("Base Position After Step:")
print(env.base_pos)

print("Episode Length After Step:")
print(env.episode_length_buf)

print("Reward:")
print(rewards)

print("Last Actions:")
print(env.last_actions)


# 全環境のリセットを確認
print("\n===== Full Reset Test =====")

observations = env.reset()

print("Base Position:")
print(env.base_pos)

print("Episode Length:")
print(env.episode_length_buf)

print("Reset Buffer:")
print(env.reset_buf)

print("Observation Shape:")
print(observations.shape)

print("All Observations Finite:")
print(torch.isfinite(observations).all().item())