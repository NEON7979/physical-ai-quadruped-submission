import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv
from models.actor_critic import ActorCritic
from algorithms.rollout_buffer import RolloutBuffer


def main():

    # 基本設定
    device = torch.device("cuda:0")
    num_envs = 4
    num_steps = 24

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
    ).to(device)

    # Rollout Bufferの生成
    buffer = RolloutBuffer(
        num_steps=num_steps,
        num_envs=num_envs,
        num_obs=env.num_obs,
        num_actions=env.num_actions,
        device=device,
    )

    # 初期観測を取得
    observations = env.reset()

    print("===== Rollout Configuration =====")
    print("Number of Environments:", num_envs)
    print("Number of Steps:", num_steps)
    print("Total Transitions:", num_envs * num_steps)

    # 勾配を計算せずに経験データを収集
    with torch.no_grad():

        for step in range(num_steps):

            # 行動前の観測情報を保存
            current_obs = observations.clone()

            # Actor-Criticから行動と状態価値を取得
            actions, log_probs, values = model.act(
                current_obs
            )

            # 環境を1ステップ進める
            next_obs, rewards, dones = env.step(actions)

            # リセット前の状態価値を計算
            next_values = model.get_value(
                env.final_obs_buf
            )

            # 経験データを保存
            buffer.add(
                observations=current_obs,
                actions=actions,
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

            if step % 5 == 0 or step == num_steps - 1:

                print(f"\n===== Step {step} =====")
                print("Mean Reward:", rewards.mean().item())
                print("Done Count:", dones.sum().item())
                print("Buffer Position:", buffer.step)

    # 保存されたデータの形状を確認
    print("\n===== Buffer Shapes =====")

    print("Observations:", buffer.observations.shape)
    print("Actions:", buffer.actions.shape)
    print("Rewards:", buffer.rewards.shape)
    print("Dones:", buffer.dones.shape)
    print("Values:", buffer.values.shape)
    print("Log Probabilities:", buffer.log_probs.shape)
    print("Next Values:", buffer.next_values.shape)
    print("Terminated:", buffer.terminated.shape)
    print("Time Outs:", buffer.time_outs.shape)

    # 最初の経験データを確認
    print("\n===== First Transition (Robot 0) =====")

    print("Observation:")
    print(buffer.observations[0, 0])

    print("Action:")
    print(buffer.actions[0, 0])

    print("Reward:")
    print(buffer.rewards[0, 0])

    print("Value:")
    print(buffer.values[0, 0])

    print("Next Value:")
    print(buffer.next_values[0, 0])

    print("Log Probability:")
    print(buffer.log_probs[0, 0])

    # 保存データの検証
    assert buffer.is_full()

    assert buffer.observations.shape == (
        num_steps, num_envs, env.num_obs
    )

    assert buffer.actions.shape == (
        num_steps, num_envs, env.num_actions
    )

    assert buffer.rewards.shape == (
        num_steps, num_envs
    )

    # 異常値の確認
    for data in (
        buffer.observations,
        buffer.actions,
        buffer.rewards,
        buffer.values,
        buffer.next_values,
        buffer.log_probs,
    ):
        assert torch.isfinite(data).all().item()

    # 終了判定の整合性を確認
    assert torch.equal(
        buffer.dones,
        buffer.terminated | buffer.time_outs,
    )

    # 行動の再評価による整合性の確認
    with torch.no_grad():

        evaluated_log_probs, _, evaluated_values = (
            model.evaluate_actions(
                buffer.observations[0],
                buffer.actions[0],
            )
        )

    log_probs_match = torch.allclose(
        buffer.log_probs[0],
        evaluated_log_probs,
    )

    values_match = torch.allclose(
        buffer.values[0],
        evaluated_values,
    )

    assert log_probs_match
    assert values_match

    print("\n===== Validation =====")
    print("Buffer Is Full:", buffer.is_full())
    print("All Data Finite: True")
    print("Termination Flags Match: True")
    print("Log Probabilities Match:", log_probs_match)
    print("Values Match:", values_match)

    # 保存位置の初期化を確認
    buffer.clear()

    assert buffer.step == 0
    assert not buffer.is_full()

    print("Buffer Position After Clear:", buffer.step)
    print("All Tests Passed!")


if __name__ == "__main__":

    main()