import math

import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


# 関節の可動限界を取得する
def get_joint_limits(env):

    lower, upper = env.robot.get_dofs_limit(
        dofs_idx_local=env.motor_dof_indices,
    )

    lower = torch.as_tensor(
        lower,
        device=env.device,
    ).reshape(-1, env.num_actions)[0]

    upper = torch.as_tensor(
        upper,
        device=env.device,
    ).reshape(-1, env.num_actions)[0]

    return lower, upper


# 周期的なテスト用行動を生成する
def generate_actions(env, time, frequency=1.0):

    phase = 2.0 * math.pi * frequency * time

    wave = math.sin(phase)

    actions = torch.zeros(
        (env.num_envs, env.num_actions),
        device=env.device,
    )

    # 左前脚
    actions[:, 1] = wave
    actions[:, 2] = -wave

    # 右前脚
    actions[:, 4] = -wave
    actions[:, 5] = wave

    # 左後脚
    actions[:, 7] = -wave
    actions[:, 8] = wave

    # 右後脚
    actions[:, 10] = wave
    actions[:, 11] = -wave

    return actions


# 指定されたaction_scaleで比較実験を行う
@torch.no_grad()
def evaluate_action_scale(
    env,
    action_scale,
    num_steps=1000,
    warmup_steps=200,
    frequency=1.0,
):

    # 行動範囲の設定
    env.action_scale = action_scale

    # 関節可動限界の取得
    lower, upper = get_joint_limits(env)

    # テスト中に使用する最大行動振幅
    amplitude = torch.tensor(
        [
            0.0, 1.0, 1.0,
            0.0, 1.0, 1.0,
            0.0, 1.0, 1.0,
            0.0, 1.0, 1.0,
        ],
        device=env.device,
    )

    # テスト中の目標関節角度の範囲
    target_min = (
        env.default_dof_pos
        - action_scale * amplitude
    )

    target_max = (
        env.default_dof_pos
        + action_scale * amplitude
    )

    # 関節可動限界を超えるか確認
    invalid = (
        (target_min < lower)
        | (target_max > upper)
    )

    if invalid.any().item():

        print(
            f"\nSkipped: action_scale={action_scale}"
        )

        for i, name in enumerate(env.motor_names):

            if invalid[i].item():
                print(f"Joint limit exceeded: {name}")

        return None

    # 環境を初期化
    env.reset()

    # 評価データの保存領域
    target_history = []
    position_history = []
    velocity_history = []
    height_history = []
    gravity_history = []

    total_terminated = 0

    # シミュレーションループ
    for step in range(num_steps):

        # 最初はゼロ行動で姿勢を安定させる
        if step < warmup_steps:

            actions = torch.zeros(
                (env.num_envs, env.num_actions),
                device=env.device,
            )

        else:

            time = (
                step - warmup_steps
            ) * env.dt

            actions = generate_actions(
                env,
                time,
                frequency,
            )

        # 今回の目標関節角度を計算
        target_pos = (
            env.default_dof_pos
            + env.action_scale * actions
        )

        # シミュレーションを進める
        env.step(actions)

        # リセット前の状態を取得
        actual_pos = env.final_obs_buf[:, 12:24]
        actual_vel = env.final_obs_buf[:, 24:36]

        base_height = env.final_base_pos[:, 2]

        projected_gravity = (
            env.final_obs_buf[:, 6:9]
        )

        # 初期安定化後のデータを保存
        if step >= warmup_steps:

            target_history.append(
                target_pos.clone()
            )

            position_history.append(
                actual_pos.clone()
            )

            velocity_history.append(
                actual_vel.clone()
            )

            height_history.append(
                base_height.clone()
            )

            gravity_history.append(
                projected_gravity.clone()
            )

        # 転倒回数の集計
        total_terminated += (
            env.terminated_buf.sum().item()
        )

    # 保存したデータを結合
    target_data = torch.cat(
        target_history, dim=0
    )

    position_data = torch.cat(
        position_history, dim=0
    )

    velocity_data = torch.cat(
        velocity_history, dim=0
    )

    height_data = torch.cat(
        height_history, dim=0
    )

    gravity_data = torch.cat(
        gravity_history, dim=0
    )

    # データの有限性を確認
    for data in (
        target_data,
        position_data,
        velocity_data,
        height_data,
        gravity_data,
    ):

        if not torch.isfinite(data).all().item():

            raise RuntimeError(
                f"Non-finite data: scale={action_scale}"
            )

    # 関節角度の平均絶対誤差
    position_mae = (
        position_data - target_data
    ).abs().mean(dim=0)

    # 目標関節角度の変動幅
    target_range = (
        target_data.max(dim=0).values
        - target_data.min(dim=0).values
    )

    # 実際の関節角度の変動幅
    motion_range = (
        position_data.max(dim=0).values
        - position_data.min(dim=0).values
    )

    # 関節角速度のRMS
    velocity_rms = (
        velocity_data.square()
        .mean(dim=0)
        .sqrt()
    )

    # 胴体の傾斜角
    tilt_deg = torch.rad2deg(
        torch.acos(
            (-gravity_data[:, 2])
            .clamp(-1.0, 1.0)
        )
    )

    # 動かしている8関節を抽出
    moving_mask = amplitude > 0

    # 目標振幅に対する追従誤差
    normalized_mae = (
        position_mae[moving_mask]
        / (action_scale * amplitude[moving_mask])
    ).mean()

    # 実際の関節角度の可動限界超過率
    limit_violation = (
        (position_data < lower - 1e-4)
        | (position_data > upper + 1e-4)
    ).float().mean()

    # 評価結果をまとめる
    return {
        "action_scale": action_scale,

        "mean_base_height":
            height_data.mean().item(),

        "min_base_height":
            height_data.min().item(),

        "mean_tilt_deg":
            tilt_deg.mean().item(),

        "max_tilt_deg":
            tilt_deg.max().item(),

        "mean_joint_mae":
            position_mae.mean().item(),

        "max_joint_mae":
            position_mae.max().item(),

        "normalized_mae":
            normalized_mae.item(),

        "mean_motion_range":
            motion_range.mean().item(),

        "mean_velocity_rms":
            velocity_rms.mean().item(),

        "limit_violation":
            limit_violation.item(),

        "position_mae":
            position_mae,

        "target_range":
            target_range,

        "motion_range":
            motion_range,

        "velocity_rms":
            velocity_rms,

        "total_terminated":
            total_terminated,
    }


# 各実験の詳細結果を表示する
def print_result(env, label, result):

    print(f"\n===== Experiment {label} =====")

    print("Action Scale:", result["action_scale"])

    print(
        f"Mean Base Height: "
        f"{result['mean_base_height']:.6f} m"
    )

    print(
        f"Min Base Height: "
        f"{result['min_base_height']:.6f} m"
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
        f"Mean Joint MAE: "
        f"{result['mean_joint_mae']:.6f} rad"
    )

    print(
        f"Normalized MAE: "
        f"{result['normalized_mae'] * 100:.2f}%"
    )

    print(
        f"Joint Limit Violation: "
        f"{result['limit_violation'] * 100:.4f}%"
    )

    print(
        "Total Terminated:",
        result["total_terminated"],
    )

    print("\n--- Joint Analysis ---")

    for i, name in enumerate(env.motor_names):

        print(f"\n{name}")

        print(
            f"Position MAE: "
            f"{result['position_mae'][i].item():.4f} rad"
        )

        print(
            f"Target Range: "
            f"{result['target_range'][i].item():.4f} rad"
        )

        print(
            f"Actual Range: "
            f"{result['motion_range'][i].item():.4f} rad"
        )

        print(
            f"Velocity RMS: "
            f"{result['velocity_rms'][i].item():.4f} rad/s"
        )


# 全実験の比較結果を表示する
def print_summary(results):

    print("\n===== Action Scale Comparison =====")

    print(
        f"{'Exp':<5}"
        f"{'Scale':>7}"
        f"{'Height':>10}"
        f"{'Tilt':>10}"
        f"{'MAE':>10}"
        f"{'NormErr%':>10}"
        f"{'Range':>10}"
        f"{'Vel RMS':>10}"
        f"{'Falls':>8}"
    )

    for label, result in results:

        print(
            f"{label:<5}"
            f"{result['action_scale']:>7.2f}"
            f"{result['mean_base_height']:>10.4f}"
            f"{result['mean_tilt_deg']:>10.3f}"
            f"{result['mean_joint_mae']:>10.4f}"
            f"{result['normalized_mae'] * 100:>10.2f}"
            f"{result['mean_motion_range']:>10.4f}"
            f"{result['mean_velocity_rms']:>10.4f}"
            f"{result['total_terminated']:>8d}"
        )


def main():

    device = torch.device("cuda:0")

    # 比較するaction_scale
    experiments = [
        ("A", 0.25),
        ("B", 0.35),
        ("C", 0.50),
        ("D", 0.75),
    ]

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=1,
        device=device,
        show_viewer=False,
    )

    # PDゲインを固定
    env.set_pd_gains(
        kp=60.0,
        kd=2.0,
    )

    env.clip_actions = 1.0

    # 関節可動限界を表示
    lower, upper = get_joint_limits(env)

    print("\n===== Joint Limits =====")

    for i, name in enumerate(env.motor_names):

        print(
            f"{name}: "
            f"[{lower[i].item():.4f}, "
            f"{upper[i].item():.4f}] rad"
        )

    results = []

    # 各action_scaleで比較実験を実行
    for label, action_scale in experiments:

        result = evaluate_action_scale(
            env=env,
            action_scale=action_scale,
            num_steps=1000,
            warmup_steps=200,
            frequency=1.0,
        )

        if result is None:
            continue

        results.append((label, result))

        print_result(env, label, result)

    # 比較結果を表示
    print_summary(results)

    print("\nAction Scale Comparison Completed!")


if __name__ == "__main__":
    main()