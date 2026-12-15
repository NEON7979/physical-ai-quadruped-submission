import torch
import genesis as gs
from datetime import datetime

from pathlib import Path

from train import compute_env_metrics

from envs.quadruped_env import QuadrupedEnv
from models.actor_critic import ActorCritic


# 学習済みモデルを読み込む
def load_model(checkpoint_path, env, device):

    # Checkpointの存在を確認
    if not checkpoint_path.is_file():
        raise FileNotFoundError(checkpoint_path)

    # Checkpointの読み込み
    checkpoint = torch.load(
        checkpoint_path,
        map_location=device,
        weights_only=True,
    )

    # 観測と行動の次元を確認
    assert checkpoint["num_obs"] == env.num_obs
    assert checkpoint["num_actions"] == env.num_actions

    # 学習時の行動生成方式を取得
    policy_type = checkpoint.get(
        "policy_type",
        "gaussian",
    )

    # Actor-Criticネットワークの生成
    model = ActorCritic(
        num_obs=env.num_obs,
        num_actions=env.num_actions,
        policy_type=policy_type,
    ).to(device)

    # 学習済みパラメータの読み込み
    model.load_state_dict(
        checkpoint["model_state_dict"]
    )

    # 評価モードに切り替える
    model.eval()

    # パラメータの有限性を確認
    for param in model.parameters():

        assert torch.isfinite(param).all().item()

    # Checkpointの情報を表示
    print("\n===== Checkpoint Information =====")
    print("Checkpoint Path:", checkpoint_path)
    print("Iteration:", checkpoint["iteration"])
    print("Total Timesteps:", checkpoint["total_timesteps"])
    print("Total Updates:", checkpoint["total_updates"])
    print("Observation Dimension:", checkpoint["num_obs"])
    print("Action Dimension:", checkpoint["num_actions"])
    print("Model Loaded: True")
    print("All Parameters Finite: True")
    print("Policy Type:", model.policy_type)

    return model


def main():

    # 使用するデバイス
    device = torch.device("cuda:0")

    # 推論に関する設定
    num_envs = 1
    num_steps = 3000

    # 推論方法
    use_sampling = False

    # Checkpointのパス
    checkpoint_path = (
        Path(__file__).resolve().parent
        / "checkpoints"
        / "training_20261214_194924_373653"
        / "checkpoint_000950.pt"
    )

    # 動画保存設定
    record_video = True
    video_resolution = (1280, 720)
    video_fps = 25
    video_camera_offset = (2.0, 3.0, 1.5)

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=num_envs,
        device=device,
        show_viewer=True,
        record_video=record_video,
        video_resolution=video_resolution,
        video_camera_offset=video_camera_offset,
    )

    # 学習済みモデルの読み込み
    model = load_model(
        checkpoint_path,
        env,
        device,
    )

    # 環境の初期化
    observations = env.reset()

    # 推論結果の集計
    total_reward = 0.0
    total_terminated = 0
    total_timeouts = 0

    print("\n===== Inference Started =====")

    # 環境評価指標の集計
    total_metrics = {}

    # 水平面での総移動距離
    travel_distance = 0.0

    # 行動分布の標準偏差
    mean_action_std = (
        model.log_std.detach().exp().mean().item()
    )

    print("Use Sampling:", use_sampling)
    print("Mean Action Std:", mean_action_std)

    # 関節ごとの調査データ
    action_history = []
    target_pos_history = []
    actual_pos_history = []

    # 動画の保存先を設定
    if record_video:

        checkpoint = Path(checkpoint_path)

        video_dir = (
            Path("videos")
            / checkpoint.parent.name
        )

        video_dir.mkdir(
            parents=True,
            exist_ok=True,
        )

        # 推論方法に応じてファイル名を変更
        mode = "sampling" if use_sampling else "mean_action"

        timestamp = datetime.now().strftime(
            "%Y%m%d_%H%M%S_%f"
        )

        video_path = (
            video_dir
            / f"{checkpoint.stem}_{mode}_{timestamp}.mp4"
        )

        # 録画開始
        env.video_camera.start_recording(
            save_to_filename=str(video_path),
            fps=video_fps,
        )

        print("Video Recording Started:", video_path)

    # 推論ループ
    for step in range(num_steps):

       # Actorによる行動の決定
        with torch.inference_mode():

            if use_sampling:

                actions, _, _ = model.act(
                    observations
                )

            else:

                actions = model.get_deterministic_actions(
                    observations
                )

        # 行動データの確認
        assert actions.shape == (
            num_envs,
            env.num_actions,
        )

        assert torch.isfinite(actions).all().item()

        # 移動前の胴体位置を保存
        previous_base_pos = env.base_pos.clone()

        # 環境を1ステップ進める
        observations, rewards, dones = env.step(
            actions
        )


        # クリッピング前の行動を保存
        action_history.append(
            actions.detach().clone()
        )

        # リセット前の観測から関節角度を取得
        actual_pos = env.final_obs_buf[:, 12:24]

        # リセット前に適用した目標関節角度を計算
        target_pos = (
            env.default_dof_pos
            + env.action_scale
            * actions.clamp(
                -env.clip_actions,
                env.clip_actions,
            )
        )

        # 目標関節角度を保存
        target_pos_history.append(
            target_pos.detach().clone()
        )

        # 実際の関節角度を保存
        actual_pos_history.append(
            actual_pos.detach().clone()
        )


        # 環境評価指標を取得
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

        # 水平面での移動距離を計算
        step_distance = torch.norm(
            env.final_base_pos[:, :2]
            - previous_base_pos[:, :2],
            dim=1,
        )

        # 移動距離を加算
        travel_distance += step_distance.mean().item()

        # 報酬の集計
        total_reward += rewards.mean().item()

        # 転倒などによる終了回数
        total_terminated += (
            env.terminated_buf.sum().item()
        )

        # 制限時間による終了回数
        total_timeouts += (
            env.time_out_buf & ~env.terminated_buf
        ).sum().item()

        # 推論結果の表示
        if step % 100 == 0:

            print(f"\n===== Step {step} =====")

            print(
                "Base Linear Velocity:",
                env.base_lin_vel,
            )

            print(
                "Base Height:",
                env.base_pos[:, 2],
            )

            print("Reward:", rewards)
            print("Done:", dones)

            print(
                "Total Terminated:",
                total_terminated,
            )

            print(
                "Total Timeouts:",
                total_timeouts,
            )

    # 録画終了
    if record_video:

        env.video_camera.stop_recording()

        print("Video Saved:", video_path)

    # 推論結果の表示
    print("\n===== Inference Completed =====")

    print("Total Steps:", num_steps)

    print(
        "Mean Reward:",
        total_reward / num_steps,
    )

    print("Total Terminated:", total_terminated)
    print("Total Timeouts:", total_timeouts)

    # 評価指標の平均を計算
    mean_metrics = {
        name: value / num_steps
        for name, value in total_metrics.items()
    }

    # 速度追従誤差のRMSEを計算
    mean_metrics["lin_vel_rmse"] = (
        mean_metrics.pop("lin_vel_mse").sqrt()
    )

    # 評価結果の表示
    print("\n===== Environment Metrics =====")

    for name, value in mean_metrics.items():

        print(f"{name}: {value.item():.6f}")

    print(f"Mean Action Std: {mean_action_std:.6f}")
    print(f"Travel Distance: {travel_distance:.6f} m")
    print(f"Use Sampling: {use_sampling}") 

    # 保存した関節データを結合
    action_data = torch.cat(action_history, dim=0)

    target_pos_data = torch.cat(
        target_pos_history,
        dim=0,
    )

    actual_pos_data = torch.cat(
        actual_pos_history,
        dim=0,
    )

    # 行動の統計情報
    mean_actions = action_data.mean(dim=0)
    min_actions = action_data.min(dim=0).values
    max_actions = action_data.max(dim=0).values

    # 関節ごとのクリッピング率
    clip_fractions = (
        action_data.abs() > env.clip_actions
    ).float().mean(dim=0)

    # 関節ごとの行動飽和率
    saturation_fractions = (
        action_data.clamp(
            -env.clip_actions,
            env.clip_actions,
        ).abs() >= 0.95 * env.clip_actions
    ).float().mean(dim=0)

    # 平均目標関節角度
    mean_target_pos = target_pos_data.mean(dim=0)

    # 平均実際関節角度
    mean_actual_pos = actual_pos_data.mean(dim=0)

    # 関節角度の平均絶対誤差
    position_mae = (
        target_pos_data - actual_pos_data
    ).abs().mean(dim=0)

    # 実際の関節角度の変動範囲
    joint_motion_range = (
        actual_pos_data.max(dim=0).values
        - actual_pos_data.min(dim=0).values
    )

    # 調査結果の表示
    print("\n===== Joint Analysis =====")

    for i, name in enumerate(env.motor_names):

        print(f"\n--- {name} ---")

        print(f"Mean Action: {mean_actions[i].item():.4f}")
        print(f"Min Action: {min_actions[i].item():.4f}")
        print(f"Max Action: {max_actions[i].item():.4f}")

        print(
            f"Clip Fraction: "
            f"{clip_fractions[i].item():.2%}"
        )

        print(
            f"Saturation Fraction: "
            f"{saturation_fractions[i].item():.2%}"
        )

        print(
            f"Target Position: "
            f"{mean_target_pos[i].item():.4f} rad"
        )

        print(
            f"Actual Position: "
            f"{mean_actual_pos[i].item():.4f} rad"
        )

        print(
            f"Position MAE: "
            f"{position_mae[i].item():.4f} rad"
        )

        print(
            f"Joint Motion Range: "
            f"{joint_motion_range[i].item():.4f} rad"
        )

    print("All Tests Passed!")


if __name__ == "__main__":
    main()