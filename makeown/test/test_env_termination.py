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


# 終了条件の設定を表示
print("===== Termination Settings =====")
print("Minimum Base Height:", env.min_base_height)
print("Maximum Tilt Gravity Z:", env.max_tilt_gravity_z)
print("Maximum Episode Steps:", env.max_episode_length)


# 各終了条件を個別に確認するための状態を設定
env.base_pos[:, 2] = torch.tensor(
    [0.35, 0.10, 0.35, 0.35],
    device=env.device,
)

env.projected_gravity[:, 2] = torch.tensor(
    [-1.0, -1.0, -0.3, -1.0],
    device=env.device,
)

env.episode_length_buf[:] = torch.tensor(
    [0, 0, 0, env.max_episode_length],
    device=env.device,
)


# 終了条件を判定
env._check_termination()


print("\n===== Individual Termination Test =====")

for name, result in env.termination_terms.items():
    print(f"{name}:")
    print(result)

print("Reset Buffer:")
print(env.reset_buf)


# 期待される判定結果
expected = torch.tensor(
    [False, True, True, True],
    device=env.device,
)

print("Test Passed:")
print(torch.equal(env.reset_buf, expected))


# テスト用の状態を元に戻す
env.episode_length_buf.zero_()
env._update_states()
env._check_termination()


# 行動データの生成
actions = torch.zeros(
    (env.num_envs, env.num_actions),
    device=env.device,
)


# シミュレーション
for i in range(500):

    observations, rewards, dones = env.step(actions)

    if i % 100 == 0 or dones.any().item():

        print(f"\n===== Step {i} =====")

        print("Base Height:")
        print(env.base_pos[:, 2])

        print("Projected Gravity Z:")
        print(env.projected_gravity[:, 2])

        print("Episode Length:")
        print(env.episode_length_buf)

        print("Termination Terms:")

        for name, result in env.termination_terms.items():
            print(f"{name}:")
            print(result)

        print("Done:")
        print(dones)

    # 終了した環境が存在する場合はテストを終了
    if dones.any().item():
        print("\nTermination detected.")
        break