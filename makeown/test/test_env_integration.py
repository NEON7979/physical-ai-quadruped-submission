import argparse
import time

import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


# コマンドライン引数の設定
parser = argparse.ArgumentParser()

parser.add_argument(
    "--num-envs",
    type=int,
    default=4,
)

parser.add_argument(
    "--steps",
    type=int,
    default=5000,
)

parser.add_argument(
    "--viewer",
    action="store_true",
)

args = parser.parse_args()

if args.num_envs < 1 or args.steps < 1:
    parser.error("環境数とステップ数は1以上にしてください")


# Genesisの初期化
gs.init(backend=gs.cuda)

# 乱数シードの設定
torch.manual_seed(42)

# 強化学習環境の生成
env = QuadrupedEnv(
    num_envs=args.num_envs,
    show_viewer=args.viewer,
)


# エピソードごとの累積報酬
episode_rewards = torch.zeros(
    env.num_envs,
    device=env.device,
)

# エピソードごとのステップ数
episode_lengths = torch.zeros(
    env.num_envs,
    dtype=torch.long,
    device=env.device,
)

# 環境ごとの終了回数
reset_counts = torch.zeros(
    env.num_envs,
    dtype=torch.long,
    device=env.device,
)


# 終了したエピソードの記録
completed_rewards = []
completed_lengths = []

# 終了理由ごとの回数
fall_count = 0
timeout_count = 0


print("===== Environment Information =====")
print("Number of Environments:", env.num_envs)
print("Observation Dimension:", env.num_obs)
print("Action Dimension:", env.num_actions)
print("Simulation Steps:", args.steps)
print("Viewer:", args.viewer)


# ウォームアップ
for _ in range(100):

    actions = 2.0 * torch.rand(
        (env.num_envs, env.num_actions),
        device=env.device,
    ) - 1.0

    env.step(actions)


# 測定開始前にすべての環境を初期化
env.reset()

# GPUの処理完了を待つ
torch.cuda.synchronize(env.device)

# 測定開始時刻
start_time = time.perf_counter()


# シミュレーションループ
for step in range(args.steps):

    # ランダムな行動を生成
    actions = 2.0 * torch.rand(
        (env.num_envs, env.num_actions),
        device=env.device,
    ) - 1.0

    # 環境を1ステップ進める
    observations, rewards, dones = env.step(actions)

    # 観測と報酬の形状を確認
    assert observations.shape == (
        env.num_envs,
        env.num_obs,
    )

    assert rewards.shape == (env.num_envs,)
    assert dones.shape == (env.num_envs,)
    assert dones.dtype == torch.bool

    # 観測の異常値を確認
    if not torch.isfinite(observations).all().item():
        raise RuntimeError(
            f"Invalid observation at step {step}"
        )

    # リセット前の観測の異常値を確認
    if not torch.isfinite(env.final_obs_buf).all().item():
        raise RuntimeError(
            f"Invalid final observation at step {step}"
        )

    # 報酬の異常値を確認
    if not torch.isfinite(rewards).all().item():
        raise RuntimeError(
            f"Invalid reward at step {step}"
        )

    # 累積報酬とエピソード長を更新
    episode_rewards += rewards
    episode_lengths += 1

    # 終了した環境のインデックスを取得
    done_ids = dones.nonzero(
        as_tuple=False
    ).flatten()

    # 終了したエピソードの処理
    if done_ids.numel() > 0:

        # 累積報酬とエピソード長を記録
        completed_rewards.extend(
            episode_rewards[done_ids].cpu().tolist()
        )

        completed_lengths.extend(
            episode_lengths[done_ids].cpu().tolist()
        )

        # 終了理由ごとの回数を更新
        fall_count += env.terminated_buf.sum().item()

        timeout_count += (
            env.time_out_buf
            & ~env.terminated_buf
        ).sum().item()

        # リセット回数を更新
        reset_counts[done_ids] += 1

        # 自動リセット後のエピソード長を確認
        if not (
            env.episode_length_buf[done_ids] == 0
        ).all().item():

            raise RuntimeError(
                f"Episode length reset failed at step {step}"
            )

        # 自動リセット後の胴体位置を確認
        expected_pos = env.base_init_pos.repeat(
            done_ids.numel(), 1
        )

        if not torch.allclose(
            env.base_pos[done_ids],
            expected_pos,
            atol=1e-5,
        ):
            raise RuntimeError(
                f"Base position reset failed at step {step}"
            )

        # 自動リセット後の行動履歴を確認
        if not (
            env.last_actions[done_ids] == 0
        ).all().item():

            raise RuntimeError(
                f"Action history reset failed at step {step}"
            )

        # 終了した環境の記録を初期化
        episode_rewards[done_ids] = 0.0
        episode_lengths[done_ids] = 0

    # エピソード長の整合性を確認
    if not torch.equal(
        episode_lengths,
        env.episode_length_buf,
    ):
        raise RuntimeError(
            f"Episode length mismatch at step {step}"
        )

    # 一定間隔で進捗を表示
    if (step + 1) % 500 == 0:

        print(f"\n===== Step {step + 1} =====")
        print("Completed Episodes:", len(completed_rewards))
        print("Fall Count:", fall_count)
        print("Timeout Count:", timeout_count)
        print("Mean Step Reward:", rewards.mean().item())


# GPUの処理完了を待つ
torch.cuda.synchronize(env.device)

# 実行時間を計算
elapsed_time = time.perf_counter() - start_time

# 処理した環境ステップの総数
total_transitions = env.num_envs * args.steps

# 1秒間に処理した環境ステップ数
steps_per_second = total_transitions / elapsed_time


print("\n===== Integration Test Results =====")

print("Total Transitions:", total_transitions)
print(f"Elapsed Time: {elapsed_time:.3f} seconds")
print(f"Steps Per Second: {steps_per_second:.2f}")

print("Completed Episodes:", len(completed_rewards))
print("Fall Count:", fall_count)
print("Timeout Count:", timeout_count)

print("Total Resets:", reset_counts.sum().item())
print("Minimum Resets:", reset_counts.min().item())
print("Maximum Resets:", reset_counts.max().item())

print(
    "Environments Reset At Least Once:",
    (reset_counts > 0).sum().item(),
)


# 終了したエピソードの統計情報
if completed_rewards:

    mean_reward = (
        sum(completed_rewards)
        / len(completed_rewards)
    )

    mean_length = (
        sum(completed_lengths)
        / len(completed_lengths)
    )

    print(f"Mean Episode Reward: {mean_reward:.4f}")
    print(f"Min Episode Reward: {min(completed_rewards):.4f}")
    print(f"Max Episode Reward: {max(completed_rewards):.4f}")

    print(f"Mean Episode Length: {mean_length:.2f}")
    print(f"Mean Episode Duration: {mean_length * env.dt:.3f} seconds")

else:

    print("No completed episodes.")


# 終了回数の整合性を確認
assert len(completed_rewards) == reset_counts.sum().item()

assert len(completed_rewards) == (
    fall_count + timeout_count
)

print("\nAll Observations Finite: True")
print("All Final Observations Finite: True")
print("All Rewards Finite: True")

print("Integration Test: PASSED")

if fall_count == 0:
    print("Warning: No fall termination was observed.")