import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv
from models.actor_critic import ActorCritic
from algorithms.rollout_buffer import RolloutBuffer


# 人工的なデータによるGAEの検証
def test_known_values(device):

    buffer = RolloutBuffer(
        num_steps=3,
        num_envs=3,
        num_obs=48,
        num_actions=12,
        device=device,
    )

    # 各ステップの報酬
    buffer.rewards.fill_(1.0)

    # 現在と次の状態価値
    buffer.values.fill_(0.5)
    buffer.next_values.fill_(0.5)

    # 環境1は転倒によって終了
    buffer.terminated[1, 1] = True
    buffer.dones[1, 1] = True

    # 環境2は時間制限によって終了
    buffer.time_outs[1, 2] = True
    buffer.dones[1, 2] = True

    # Bufferを保存済みの状態にする
    buffer.step = buffer.num_steps

    # 計算結果を確認しやすくするための設定
    buffer.compute_returns_and_advantages(
        gamma=1.0,
        gae_lambda=1.0,
    )

    expected_advantages = torch.tensor(
        [
            [3.0, 1.5, 2.0],
            [2.0, 0.5, 1.0],
            [1.0, 1.0, 1.0],
        ],
        device=device,
    )

    expected_returns = (
        expected_advantages + 0.5
    )

    print("===== Known Values Test =====")

    print("Calculated Advantages:")
    print(buffer.advantages)

    print("Expected Advantages:")
    print(expected_advantages)

    print("Calculated Returns:")
    print(buffer.returns)

    assert torch.allclose(
        buffer.advantages,
        expected_advantages,
    )

    assert torch.allclose(
        buffer.returns,
        expected_returns,
    )

    print("Known Values Test Passed!")


# 実際のロボット環境によるGAEの検証
def main():

    device = torch.device("cuda:0")

    num_envs = 4
    num_steps = 24

    gamma = 0.99
    gae_lambda = 0.95

    # 人工データによる検証
    test_known_values(device)

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=num_envs,
        device=device,
        show_viewer=False,
    )

    # Actor-Criticの生成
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

    observations = env.reset()

    # 経験データの収集
    with torch.no_grad():

        for step in range(num_steps):

            current_obs = observations.clone()

            actions, log_probs, values = model.act(
                current_obs
            )

            next_obs, rewards, dones = env.step(
                actions
            )

            next_values = model.get_value(
                env.final_obs_buf
            )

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

            observations = next_obs

    # GAEの計算
    buffer.compute_returns_and_advantages(
        gamma=gamma,
        gae_lambda=gae_lambda,
    )

    print("\n===== GAE Configuration =====")
    print("Gamma:", gamma)
    print("GAE Lambda:", gae_lambda)

    print("\n===== GAE Results =====")
    print("Advantages Shape:", buffer.advantages.shape)
    print("Returns Shape:", buffer.returns.shape)

    print("\nAdvantages (Robot 0):")
    print(buffer.advantages[:, 0])

    print("\nReturns (Robot 0):")
    print(buffer.returns[:, 0])

    # 計算結果の検証
    assert buffer.advantages.shape == (
        num_steps, num_envs
    )

    assert buffer.returns.shape == (
        num_steps, num_envs
    )

    assert torch.isfinite(
        buffer.advantages
    ).all().item()

    assert torch.isfinite(
        buffer.returns
    ).all().item()

    # Returnの計算式を確認
    assert torch.allclose(
        buffer.returns,
        buffer.advantages + buffer.values,
    )

    # 正規化前の統計情報
    print("\n===== Before Normalization =====")

    print(
        "Mean:",
        buffer.advantages.mean().item()
    )

    print(
        "Std:",
        buffer.advantages.std(
            unbiased=False
        ).item()
    )

    # Returnを保存
    original_returns = buffer.returns.clone()

    # Advantageの正規化
    buffer.normalize_advantages()

    print("\n===== After Normalization =====")

    mean = buffer.advantages.mean()
    std = buffer.advantages.std(unbiased=False)

    print("Mean:", mean.item())
    print("Std:", std.item())

    # 正規化の検証
    assert abs(mean.item()) < 1e-5

    assert abs(std.item() - 1.0) < 1e-4

    # Returnが変更されていないか確認
    assert torch.equal(
        buffer.returns,
        original_returns,
    )

    print("\n===== Validation =====")
    print("All Data Finite: True")
    print("Returns Calculation: Passed")
    print("Advantage Normalization: Passed")
    print("Returns Unchanged: True")
    print("All Tests Passed!")


if __name__ == "__main__":

    main()