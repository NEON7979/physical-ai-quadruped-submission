import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


# 指定されたPDゲインで立位テストを行う
@torch.no_grad()
def evaluate_pd_gains(
    env,
    kp,
    kd,
    num_steps=1000,
    warmup_steps=200,
):

    # PDゲインの変更
    env.set_pd_gains(kp, kd)

    # 環境を初期状態に戻す
    env.reset()

    # ゼロ行動の生成
    actions = torch.zeros(
        (env.num_envs, env.num_actions),
        device=env.device,
    )

    # 評価データの保存領域
    position_history = []
    velocity_history = []
    height_history = []
    gravity_history = []

    total_terminated = 0
    total_timeouts = 0

    # シミュレーションループ
    for step in range(num_steps):

        env.step(actions)

        # リセット前の状態を取得
        actual_pos = env.final_obs_buf[:, 12:24]
        actual_vel = env.final_obs_buf[:, 24:36]
        base_height = env.final_base_pos[:, 2]
        projected_gravity = env.final_obs_buf[:, 6:9]

        # 初期の過渡状態を除いて記録
        if step >= warmup_steps:

            position_history.append(actual_pos.clone())
            velocity_history.append(actual_vel.clone())
            height_history.append(base_height.clone())
            gravity_history.append(projected_gravity.clone())

        # 転倒回数の集計
        total_terminated += (
            env.terminated_buf.sum().item()
        )

        # 時間制限による終了回数
        total_timeouts += (
            env.time_out_buf & ~env.terminated_buf
        ).sum().item()

    # 保存したデータを結合
    position_data = torch.cat(position_history, dim=0)
    velocity_data = torch.cat(velocity_history, dim=0)
    height_data = torch.cat(height_history, dim=0)
    gravity_data = torch.cat(gravity_history, dim=0)

    # データの有限性を確認
    for data in (
        position_data,
        velocity_data,
        height_data,
        gravity_data,
    ):
        if not torch.isfinite(data).all().item():
            raise RuntimeError(
                f"Non-finite data: Kp={kp}, Kd={kd}"
            )

    # 関節角度の平均絶対誤差
    position_mae = (
        position_data - env.default_dof_pos
    ).abs().mean(dim=0)

    # 関節角度の変動範囲
    motion_range = (
        position_data.max(dim=0).values
        - position_data.min(dim=0).values
    )

    # 関節角度の標準偏差
    position_std = position_data.std(
        dim=0,
        unbiased=False,
    )

    # 関節角速度のRMSE
    velocity_rms = (
        velocity_data.square().mean(dim=0).sqrt()
    )

    # 胴体の傾きを角度に変換
    tilt_deg = torch.rad2deg(
        torch.acos(
            (-gravity_data[:, 2]).clamp(-1.0, 1.0)
        )
    )

    # 評価結果をまとめる
    result = {
        "kp": kp,
        "kd": kd,

        "mean_base_height":
            height_data.mean().item(),

        "base_height_std":
            height_data.std(unbiased=False).item(),

        "mean_tilt_deg":
            tilt_deg.mean().item(),

        "max_tilt_deg":
            tilt_deg.max().item(),

        "mean_projected_gravity":
            gravity_data.mean(dim=0),

        "mean_joint_mae":
            position_mae.mean().item(),

        "max_joint_mae":
            position_mae.max().item(),

        "mean_motion_range":
            motion_range.mean().item(),

        "mean_joint_velocity_rms":
            velocity_rms.mean().item(),

        "mean_actual_pos":
            position_data.mean(dim=0),

        "position_mae":
            position_mae,

        "motion_range":
            motion_range,

        "position_std":
            position_std,

        "velocity_rms":
            velocity_rms,

        "total_terminated":
            total_terminated,

        "total_timeouts":
            total_timeouts,
    }

    return result


# 各実験の詳細結果を表示する
def print_result(env, label, result):

    print(f"\n===== Experiment {label} =====")

    print("Kp:", result["kp"])
    print("Kd:", result["kd"])

    print(
        f"Mean Base Height: "
        f"{result['mean_base_height']:.6f} m"
    )

    print(
        f"Base Height Std: "
        f"{result['base_height_std']:.6f} m"
    )

    print(
        f"Mean Tilt: "
        f"{result['mean_tilt_deg']:.4f} deg"
    )

    print(
        f"Max Tilt: "
        f"{result['max_tilt_deg']:.4f} deg"
    )

    print(
        "Mean Projected Gravity:",
        result["mean_projected_gravity"],
    )

    print(
        "Total Terminated:",
        result["total_terminated"],
    )

    print(
        "Total Timeouts:",
        result["total_timeouts"],
    )

    print("\n--- Joint Analysis ---")

    for i, name in enumerate(env.motor_names):

        print(f"\n{name}")

        print(
            f"Target Position: "
            f"{env.default_dof_pos[i].item():.4f} rad"
        )

        print(
            f"Actual Position: "
            f"{result['mean_actual_pos'][i].item():.4f} rad"
        )

        print(
            f"Position MAE: "
            f"{result['position_mae'][i].item():.4f} rad"
        )

        print(
            f"Motion Range: "
            f"{result['motion_range'][i].item():.6f} rad"
        )

        print(
            f"Position Std: "
            f"{result['position_std'][i].item():.6f} rad"
        )

        print(
            f"Velocity RMS: "
            f"{result['velocity_rms'][i].item():.6f} rad/s"
        )


# 全実験の比較結果を表示する
def print_summary(results):

    print("\n===== PD Gain Comparison =====")

    print(
        f"{'Exp':<5}"
        f"{'Kp':>6}"
        f"{'Kd':>6}"
        f"{'Height':>10}"
        f"{'Tilt':>10}"
        f"{'MAE':>10}"
        f"{'Max MAE':>10}"
        f"{'Range':>10}"
        f"{'Vel RMS':>10}"
        f"{'Falls':>8}"
    )

    for label, result in results:

        print(
            f"{label:<5}"
            f"{result['kp']:>6.1f}"
            f"{result['kd']:>6.1f}"
            f"{result['mean_base_height']:>10.4f}"
            f"{result['mean_tilt_deg']:>10.3f}"
            f"{result['mean_joint_mae']:>10.4f}"
            f"{result['max_joint_mae']:>10.4f}"
            f"{result['mean_motion_range']:>10.5f}"
            f"{result['mean_joint_velocity_rms']:>10.5f}"
            f"{result['total_terminated']:>8d}"
        )


def main():

    # テスト設定
    device = torch.device("cuda:0")

    num_steps = 1000
    warmup_steps = 200

    # 比較するPDゲイン
    experiments = [
        ("A", 30.0, 1.0),
        ("B", 40.0, 1.0),
        ("C", 50.0, 1.0),
        ("D", 60.0, 1.0),
        ("E", 60.0, 2.0),
    ]

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=1,
        device=device,
        show_viewer=False,
    )

    results = []

    # 各PDゲインで比較実験を行う
    for label, kp, kd in experiments:

        result = evaluate_pd_gains(
            env=env,
            kp=kp,
            kd=kd,
            num_steps=num_steps,
            warmup_steps=warmup_steps,
        )

        results.append((label, result))

        print_result(env, label, result)

    # 全実験の比較結果
    print_summary(results)

    print("\nPD Gain Comparison Completed!")


if __name__ == "__main__":
    main()