import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


def main():

    device = torch.device("cuda:0")

    gs.init(backend=gs.cuda)

    # 確認用の強化学習環境を生成
    env = QuadrupedEnv(
        num_envs=1,
        device=device,
        show_viewer=False,
    )

    # 関節の可動範囲を取得
    lower, upper = env.robot.get_dofs_limit(
        dofs_idx_local=env.motor_dof_indices
    )

    # 初期関節角度
    default_pos = env.default_dof_pos

    # 行動によって指定される目標角度の範囲
    target_min = default_pos - env.action_scale * env.clip_actions
    target_max = default_pos + env.action_scale * env.clip_actions

    print("\n===== Joint Limits =====")
    print("Lower Limits:", lower)
    print("Upper Limits:", upper)

    print("\n===== Default Joint Positions =====")
    print(default_pos)

    print("\n===== Target Position Range =====")
    print("Minimum:", target_min)
    print("Maximum:", target_max)

    # 初期関節角度の確認
    default_valid = (
        (default_pos >= lower)
        & (default_pos <= upper)
    )

    # 目標関節角度の範囲を確認
    target_valid = (
        (target_min >= lower)
        & (target_max <= upper)
    )

    print("\n===== Validation =====")
    print("Default Positions Valid:", default_valid)
    print("Target Range Valid:", target_valid)

    print(
        "All Default Positions Valid:",
        default_valid.all().item()
    )

    print(
        "All Target Positions Valid:",
        target_valid.all().item()
    )


if __name__ == "__main__":
    main()