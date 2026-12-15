import torch

from models.actor_critic import ActorCritic


def main():

    # 使用する計算デバイス
    device = torch.device("cuda:0")

    # テスト用の環境数
    num_envs = 512

    # 観測と行動の次元数
    num_obs = 48
    num_actions = 12

    # Actor・Criticネットワークを生成してGPUに転送
    model = ActorCritic(
        num_obs=num_obs,
        num_actions=num_actions,
    ).to(device)

    # ネットワークの構造を表示
    print("===== Network Structure =====")
    print(model)

    # 学習対象パラメータ数を計算
    actor_params = sum(
        p.numel() for p in model.actor.parameters()
    )

    critic_params = sum(
        p.numel() for p in model.critic.parameters()
    )

    std_params = model.log_std.numel()

    total_params = sum(
        p.numel() for p in model.parameters()
    )

    print("\n===== Parameter Information =====")
    print("Actor Parameters:", actor_params)
    print("Critic Parameters:", critic_params)
    print("Log Std Parameters:", std_params)
    print("Total Parameters:", total_params)

    # テスト用の観測データをGPU上に生成
    observations = torch.randn(
        num_envs,
        num_obs,
        device=device,
    )

    # 勾配を計算せずにネットワークを実行
    with torch.no_grad():

        # 行動分布の平均と状態価値を取得
        action_mean, values = model(observations)

        # 行動の確率分布を生成
        distribution = model.get_distribution(observations)

        # 1回目の行動サンプリング
        actions1, log_probs1, values1 = model.act(
            observations
        )

        # 2回目の行動サンプリング
        actions2, log_probs2, values2 = model.act(
            observations
        )

        # 1回目の行動を再評価
        evaluated_log_probs, entropy, evaluated_values = (
            model.evaluate_actions(observations, actions1)
        )

    # テンソルの形状を確認
    print("\n===== Tensor Shapes =====")
    print("Observation Shape:", observations.shape)
    print("Action Mean Shape:", action_mean.shape)
    print("Standard Deviation Shape:", distribution.stddev.shape)
    print("Actions Shape:", actions1.shape)
    print("Log Probabilities Shape:", log_probs1.shape)
    print("Value Shape:", values1.shape)
    print("Entropy Shape:", entropy.shape)

    # 最初のロボットの確率分布を表示
    print("\n===== Robot 0 Distribution =====")

    print("Action Mean:")
    print(action_mean[0])

    print("Standard Deviation:")
    print(distribution.stddev[0])

    # 最初のロボットのサンプリング結果を表示
    print("\n===== Robot 0 First Sampling =====")

    print("Actions:")
    print(actions1[0])

    print("Log Probability:")
    print(log_probs1[0])

    print("Value:")
    print(values1[0])

    # 2回目のサンプリング結果を表示
    print("\n===== Robot 0 Second Sampling =====")

    print("Actions:")
    print(actions2[0])

    # 行動の再評価結果を表示
    print("\n===== Robot 0 Action Evaluation =====")

    print("Evaluated Log Probability:")
    print(evaluated_log_probs[0])

    print("Entropy:")
    print(entropy[0])

    print("Evaluated Value:")
    print(evaluated_values[0])

    # GPU上で計算されていることを確認
    print("\n===== Device Information =====")
    print("Observation Device:", observations.device)
    print("Action Mean Device:", action_mean.device)
    print("Actions Device:", actions1.device)
    print("Log Probabilities Device:", log_probs1.device)
    print("Value Device:", values1.device)
    print("Entropy Device:", entropy.device)

    # 出力の形状を検査
    assert action_mean.shape == (num_envs, num_actions)
    assert distribution.stddev.shape == (num_envs, num_actions)
    assert actions1.shape == (num_envs, num_actions)
    assert actions2.shape == (num_envs, num_actions)
    assert log_probs1.shape == (num_envs,)
    assert log_probs2.shape == (num_envs,)
    assert values.shape == (num_envs,)
    assert values1.shape == (num_envs,)
    assert values2.shape == (num_envs,)
    assert entropy.shape == (num_envs,)

    # 異常値を検査
    assert torch.isfinite(action_mean).all().item()
    assert torch.isfinite(distribution.stddev).all().item()
    assert torch.isfinite(actions1).all().item()
    assert torch.isfinite(actions2).all().item()
    assert torch.isfinite(log_probs1).all().item()
    assert torch.isfinite(log_probs2).all().item()
    assert torch.isfinite(values1).all().item()
    assert torch.isfinite(values2).all().item()
    assert torch.isfinite(entropy).all().item()
    assert torch.isfinite(evaluated_log_probs).all().item()
    assert torch.isfinite(evaluated_values).all().item()

    # サンプリングと再評価の整合性を確認
    std_match = torch.allclose(
        distribution.stddev,
        torch.ones_like(distribution.stddev)
    )

    log_probs_match = torch.allclose(
        log_probs1,
        evaluated_log_probs
    )

    actions_match = torch.allclose(
        actions1,
        actions2
    )

    values_match = (
        torch.allclose(values, values1)
        and torch.allclose(values1, values2)
        and torch.allclose(values1, evaluated_values)
    )

    print("\n===== Consistency Check =====")
    print("Initial Standard Deviation Is 1:", std_match)
    print("Log Probabilities Match:", log_probs_match)
    print("Sampled Actions Match:", actions_match)
    print("Values Match:", values_match)

    # 整合性を検査
    assert std_match
    assert log_probs_match
    assert not actions_match
    assert values_match

    print("\n===== Validation =====")
    print("All Tests Passed!")


if __name__ == "__main__":

    main()