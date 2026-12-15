import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


def main():

    # テスト設定
    device = torch.device("cuda:0")
    num_envs = 1
    num_steps = 1000

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=num_envs,
        device=device,
        show_viewer=True,
    )

    # 環境の初期化
    env.reset()

    # すべての行動を0に設定
    actions = torch.zeros(
        (num_envs, env.num_actions),
        device=device,
    )

    # 評価データの保存
    position_history = []
    height_history = []
    gravity_history = []

    total_terminated = 0

    print("===== Standing Test =====")
    print("Kp:", env.kp)
    print("Kd:", env.kd)
    print("Default Joint Position:")
    print(env.default_dof_pos)

    # シミュレーションループ
    for step in range(num_steps):

        observations, rewards, dones = env.step(
            actions
        )

        # リセット前の状態を取得
        actual_pos = env.final_obs_buf[:, 12:24]
        base_height = env.final_base_pos[:, 2]
        projected_gravity = env.final_obs_buf[:, 6:9]

        # 初期の過渡状態を除いて記録
        if step >= 200:

            position_history.append(
                actual_pos.clone()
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

        # 途中経過の表示
        if step % 100 == 0:

            print(f"\n===== Step {step} =====")

            print("Base Height:")
            print(base_height)

            print("Projected Gravity:")
            print(projected_gravity)

            print("Actual Joint Position:")
            print(actual_pos)

            print("Total Terminated:")
            print(total_terminated)

    # 保存したデータを結合
    position_data = torch.cat(
        position_history,
        dim=0,
    )

    height_data = torch.cat(
        height_history,
        dim=0,
    )

    gravity_data = torch.cat(
        gravity_history,
        dim=0,
    )

    # 平均関節角度
    mean_actual_pos = position_data.mean(dim=0)

    # 関節角度の平均絶対誤差
    position_mae = (
        position_data - env.default_dof_pos
    ).abs().mean(dim=0)

    # 関節角度の変動範囲
    motion_range = (
        position_data.max(dim=0).values
        - position_data.min(dim=0).values
    )

    # 姿勢の評価結果
    print("\n===== Standing Result =====")

    print("Mean Base Height:")
    print(height_data.mean().item())

    print("Mean Projected Gravity:")
    print(gravity_data.mean(dim=0))

    print("Total Terminated:")
    print(total_terminated)

    # 関節ごとの評価結果
    print("\n===== Joint Analysis =====")

    for i, name in enumerate(env.motor_names):

        print(f"\n--- {name} ---")

        print(
            f"Target Position: "
            f"{env.default_dof_pos[i].item():.4f} rad"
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
            f"{motion_range[i].item():.4f} rad"
        )

    print("\nStanding Test Completed!")


if __name__ == "__main__":
    main()