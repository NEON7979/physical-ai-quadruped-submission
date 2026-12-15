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


# 行動データの生成
actions = torch.zeros(
    (env.num_envs, env.num_actions),
    device=env.device,
)

# 環境ごとに異なる行動を設定
actions[0, :] = 0.0
actions[1, :] = 0.5
actions[2, :] = -0.5
actions[3, :] = 2.0


print("===== Input Actions =====")
print(actions)


# シミュレーション
for i in range(500):

    # 250ステップ目で行動を反転
    if i == 250:
        actions = -actions

    # 観測と報酬を取得
    observations, rewards = env.step(actions)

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

        print("Observation Shape:")
        print(observations.shape)

        print("All Rewards Finite:")
        print(torch.isfinite(rewards).all().item())

        print("All Observations Finite:")
        print(torch.isfinite(observations).all().item())