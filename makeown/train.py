import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv
from models.actor_critic import ActorCritic
from algorithms.rollout_buffer import RolloutBuffer
from algorithms.ppo import PPO

import csv
import time

from datetime import datetime
from pathlib import Path

# 学習ログファイルを初期化する
def initialize_log():

    # ログ保存ディレクトリ
    log_dir = Path(__file__).resolve().parent / "logs"

    log_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    # 学習開始日時を取得
    timestamp = datetime.now().strftime(
        "%Y%m%d_%H%M%S_%f"
    )

    # ログファイルのパス
    log_path = log_dir / f"training_{timestamp}.csv"

    # 記録する学習指標
    fieldnames = [
        "iteration",
        "total_timesteps",
        "elapsed_time",
        "mean_reward",
        "completed_episodes",
        "terminated_episodes",
        "timeout_episodes",
        "total_loss",
        "policy_loss",
        "value_loss",
        "entropy",
        "ratio_mean",
        "ratio_min",
        "ratio_max",
        "clip_fraction",
        "grad_norm",
        "num_updates",
        "mean_forward_velocity",
        "lin_vel_rmse",
        "mean_base_height",
        "mean_action_std",
        "action_clip_fraction",
        "reward_tracking_lin_vel",
        "reward_tracking_ang_vel",
        "reward_orientation",
        "reward_vertical_velocity",
        "reward_action_rate",
        "reward_termination",
        "reward_base_height",
        "mean_action_std",
        "action_clip_fraction",
        "action_saturation_fraction",
        "reward_tracking_lin_vel",
        "reward_feet_air_time",
    ]

    # CSVファイルにヘッダーを書き込む
    with log_path.open("w", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writeheader()

    return log_path, fieldnames

# 1回分の学習結果をログに保存する
def save_log(log_path, fieldnames, log_data):

    # CSVファイルに学習結果を追記
    with log_path.open("a", newline="") as file:

        writer = csv.DictWriter(
            file,
            fieldnames=fieldnames,
        )

        writer.writerow(log_data)


# Checkpointの保存先を初期化する
def initialize_checkpoint_dir(log_path):

    # Checkpointの保存ディレクトリ
    checkpoint_dir = (
        Path(__file__).resolve().parent
        / "checkpoints"
        / log_path.stem
    )

    # ディレクトリを生成
    checkpoint_dir.mkdir(
        parents=True,
        exist_ok=True,
    )

    return checkpoint_dir


# 学習状態をCheckpointとして保存する
def save_checkpoint(
    checkpoint_path,
    model,
    ppo,
    iteration,
    total_timesteps,
    total_updates,
):

    # 保存する学習状態
    checkpoint = {
        "model_state_dict": model.state_dict(),
        "optimizer_state_dict": ppo.optimizer.state_dict(),
        "iteration": iteration,
        "total_timesteps": total_timesteps,
        "total_updates": total_updates,
        "num_obs": model.num_obs,
        "num_actions": model.num_actions,
        "policy_type": model.policy_type,
    }

    # Checkpointをファイルに保存
    torch.save(
        checkpoint,
        checkpoint_path,
    )

    print("Checkpoint Saved:", checkpoint_path)


# 1ステップ分の環境評価指標を取得する
@torch.no_grad()
def compute_env_metrics(env, actions):

    # リセット前の並進速度
    base_lin_vel = env.final_obs_buf[:, :3]

    # 目標並進速度との二乗誤差
    lin_vel_error = torch.sum(
        (env.commands[:, :2]
         - base_lin_vel[:, :2]) ** 2,
        dim=1,
    )

    # 各評価指標の計算
    metrics = {
        "mean_forward_velocity":
            base_lin_vel[:, 0].mean(),

        "lin_vel_mse":
            lin_vel_error.mean(),

        "mean_base_height":
            env.final_base_pos[:, 2].mean(),

        "action_clip_fraction":
            (
                actions.abs() > env.clip_actions
            ).float().mean(),

        "action_saturation_fraction":
            (
                actions.clamp(
                    -env.clip_actions,
                    env.clip_actions,
                ).abs() >= 0.95 * env.clip_actions
            ).float().mean(),
    }

    # 各報酬項目の平均値
    for name, reward in env.reward_terms.items():

        metrics[f"reward_{name}"] = (
            reward * env.reward_scales[name]
        ).mean()

    return metrics


# 経験データを収集する
@torch.no_grad()
def collect_rollout(env, model, buffer, observations):

    # Bufferが初期化されていることを確認
    assert buffer.step == 0

    # 評価指標の集計
    total_metrics = {}

    # 指定されたステップ数だけ経験を収集
    for step in range(buffer.num_steps):

        # 現在の観測情報を保存
        current_obs = observations.clone()

        # 現在の方策から行動を生成
        actions, raw_actions, log_probs, values = model.act(
            current_obs,
            return_raw_actions=True,
        )

        # 環境を1ステップ進める
        next_obs, rewards, dones = env.step(
            actions
        )

        # 環境の評価指標を取得
        step_metrics = compute_env_metrics(
            env,
            actions,
        )

        # 評価指標を加算
        for name, value in step_metrics.items():

            if name not in total_metrics:
                total_metrics[name] = value.clone()

            else:
                total_metrics[name] += value

        # リセット前の観測から次の状態価値を計算
        next_values = model.get_value(
            env.final_obs_buf
        )

        # 経験データを保存
        buffer.add(
            observations=current_obs,
            actions=raw_actions,
            rewards=rewards,
            dones=dones,
            values=values,
            log_probs=log_probs,
            next_values=next_values,
            terminated=env.terminated_buf,
            time_outs=env.time_out_buf,
        )

        # 次のステップの観測情報
        observations = next_obs

    # すべての経験データが保存されたことを確認
    assert buffer.is_full()

    # 評価指標の平均を計算
    mean_metrics = {
        name: value / buffer.num_steps
        for name, value in total_metrics.items()
    }

    # 速度追従誤差のRMSEを計算
    mean_metrics["lin_vel_rmse"] = (
        mean_metrics.pop("lin_vel_mse").sqrt()
    )

    # 最後の観測情報と評価指標を返す
    return observations, mean_metrics


def main():

    # 使用するデバイス
    device = torch.device("cuda:0")

    # 学習に関する設定
    num_envs = 4096
    num_steps = 24
    num_iterations = 1000

    num_mini_batches = 4
    num_epochs = 5

    gamma = 0.99
    gae_lambda = 0.95

    #探索に関する設定
    init_std=0.5
    entropy_coef = 0.001

    # Checkpointの保存間隔
    save_interval = 50

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=num_envs,
        device=device,
        show_viewer=False,
    )

    # Actor-Criticネットワークの生成
    model = ActorCritic(
        num_obs=env.num_obs,
        num_actions=env.num_actions,
        init_std=init_std,
        policy_type="squashed_gaussian",
    ).to(device)

    # Rollout Bufferの生成
    buffer = RolloutBuffer(
        num_steps=num_steps,
        num_envs=num_envs,
        num_obs=env.num_obs,
        num_actions=env.num_actions,
        device=device,
    )

    # PPOの生成
    ppo = PPO(
        actor_critic=model,
        entropy_coef=entropy_coef,
    )

    # 学習開始前に環境を初期化
    observations = env.reset()

    # 学習設定の表示
    print("===== Training Configuration =====")
    print("Device:", device)
    print("Number of Environments:", num_envs)
    print("Rollout Steps:", num_steps)
    print("Iterations:", num_iterations)
    print("Mini-batches:", num_mini_batches)
    print("Epochs:", num_epochs)
    print("Initial Action Std:", init_std)
    print("Entropy Coefficient:", entropy_coef)
    print("Policy Type:", model.policy_type)

    # パラメータ更新回数の集計
    total_updates = 0

    # 学習ログの初期化
    log_path, fieldnames = initialize_log()

    # Checkpoint保存先の初期化
    checkpoint_dir = initialize_checkpoint_dir(
        log_path
    )

    print("Checkpoint Directory:", checkpoint_dir)

    # 学習開始時間を記録
    start_time = time.perf_counter()

    print("Log File:", log_path)

    # 学習ループ
    for iteration in range(num_iterations):

        # 経験収集時の行動分布の標準偏差
        mean_action_std = (
            model.log_std.detach().exp().mean().item()
        )

        # 1. 経験データの収集
        observations,  rollout_metrics = collect_rollout(
            env=env,
            model=model,
            buffer=buffer,
            observations=observations,
        )

        # 2. GAE・Returnの計算
        buffer.compute_returns_and_advantages(
            gamma=gamma,
            gae_lambda=gae_lambda,
        )

        # 3. Advantageの正規化
        buffer.normalize_advantages()

        # 4. PPOによるミニバッチ学習
        update_info = ppo.update_from_buffer(
            buffer=buffer,
            num_mini_batches=num_mini_batches,
            num_epochs=num_epochs,
        )

        # パラメータ更新回数を加算
        total_updates += update_info["num_updates"]

        # 今回のRolloutの平均報酬
        mean_reward = buffer.rewards.mean().item()

        # 今回のRolloutで終了したエピソード数
        num_dones = buffer.dones.sum().item()

        # 学習結果の表示
        print(
            f"\n===== Iteration "
            f"{iteration + 1}/{num_iterations} ====="
        )

        print(f"Mean Reward: {mean_reward:.6f}")
        print(f"Completed Episodes: {num_dones}")

        for name, value in update_info.items():

            if name == "num_updates":
                print(f"{name}: {value}")

            else:
                print(f"{name}: {value.item():.6f}")

        # 学習指標の有限性を確認
        for name, value in update_info.items():

            if name != "num_updates":
                assert torch.isfinite(value).all().item()

        # ネットワークのパラメータの有限性を確認
        for param in model.parameters():

            assert torch.isfinite(param).all().item()

        # 1回のIterationの更新回数を確認
        assert update_info["num_updates"] == (
            num_mini_batches * num_epochs
        )

        # 転倒などによって終了したエピソード数
        num_terminated = buffer.terminated.sum().item()

        # 転倒せずに制限時間に到達したエピソード数
        num_timeouts = (
            buffer.time_outs & ~buffer.terminated
        ).sum().item()

        # 学習ログの作成
        log_data = {
            "iteration": iteration + 1,

            "total_timesteps": (
                (iteration + 1) * num_steps * num_envs
            ),

            "elapsed_time": (
                time.perf_counter() - start_time
            ),

            "mean_reward": mean_reward,

            "completed_episodes": num_dones,

            "terminated_episodes": num_terminated,

            "timeout_episodes": num_timeouts,
        }

        # PPOの学習指標を追加
        for name, value in update_info.items():

            if name == "num_updates":
                log_data[name] = value

            else:
                log_data[name] = value.item()


        # 環境の評価指標を追加
        for name, value in rollout_metrics.items():

            log_data[name] = value.item()

        # 行動分布の標準偏差を追加
        log_data["mean_action_std"] = mean_action_std

        # 環境の評価指標を表示
        print("\n--- Environment Metrics ---")

        for name, value in rollout_metrics.items():

            print(f"{name}: {log_data[name]:.6f}")

        print(f"Mean Action Std: {mean_action_std:.6f}")

        # 学習ログを保存
        save_log(
            log_path=log_path,
            fieldnames=fieldnames,
            log_data=log_data,
        )

        print("Log Saved: True")

        # 5. Rollout Bufferの初期化
        buffer.clear()

        # 保存位置が初期化されたことを確認
        assert buffer.step == 0

        print("Buffer Cleared: True")
        print("All Parameters Finite: True")
        print("All Training Metrics Finite: True")

        # 6. Checkpointの定期保存
        if (iteration + 1) % save_interval == 0:

            checkpoint_path = (
                checkpoint_dir
                / f"checkpoint_{iteration + 1:06d}.pt"
            )

            save_checkpoint(
                checkpoint_path=checkpoint_path,
                model=model,
                ppo=ppo,
                iteration=iteration + 1,
                total_timesteps=(
                    (iteration + 1)
                    * num_steps
                    * num_envs
                ),
                total_updates=total_updates,
            )


    # 学習全体の更新回数を確認
    expected_updates = (
        num_iterations
        * num_epochs
        * num_mini_batches
    )

    assert total_updates == expected_updates

        # 最終Checkpointの保存
    final_checkpoint_path = (
        checkpoint_dir / "model_final.pt"
    )

    save_checkpoint(
        checkpoint_path=final_checkpoint_path,
        model=model,
        ppo=ppo,
        iteration=num_iterations,
        total_timesteps=(
            num_iterations
            * num_steps
            * num_envs
        ),
        total_updates=total_updates,
    )

    # 学習終了時の結果表示
    print("\n===== Training Completed =====")

    print("Total Iterations:", num_iterations)

    print(
        "Total Simulation Steps:",
        num_iterations * num_steps,
    )

    print(
        "Total Environment Transitions:",
        num_iterations * num_steps * num_envs,
    )

    print("Total Parameter Updates:", total_updates)

    print("All Tests Passed!")


if __name__ == "__main__":
    main()