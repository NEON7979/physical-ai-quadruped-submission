import torch

from models.actor_critic import ActorCritic


def main():

    torch.manual_seed(42)

    device = torch.device("cuda:0")

    num_envs = 4096
    num_obs = 48
    num_actions = 12

    # モデルの生成
    model = ActorCritic(
        num_obs=num_obs,
        num_actions=num_actions,
        init_std=0.5,
        policy_type="squashed_gaussian",
    ).to(device)

    # テスト用の観測情報
    observations = torch.randn(
        num_envs,
        num_obs,
        device=device,
    )

    # 行動の生成
    with torch.no_grad():

        actions, raw_actions, old_log_probs, values = (
            model.act(
                observations,
                return_raw_actions=True,
            )
        )

    print("===== Action Test =====")

    print("Action Shape:", actions.shape)
    print("Raw Action Shape:", raw_actions.shape)
    print("Log Prob Shape:", old_log_probs.shape)
    print("Value Shape:", values.shape)

    print("Action Min:", actions.min().item())
    print("Action Max:", actions.max().item())

    assert actions.shape == (num_envs, num_actions)
    assert raw_actions.shape == actions.shape
    assert old_log_probs.shape == (num_envs,)
    assert values.shape == (num_envs,)

    assert actions.abs().max().item() <= 1.0
    assert torch.isfinite(actions).all()
    assert torch.isfinite(old_log_probs).all()
    assert torch.allclose(actions, torch.tanh(raw_actions))

    # 行動の再評価
    new_log_probs, entropy, new_values = (
        model.evaluate_actions(
            observations,
            raw_actions,
        )
    )

    ratio = torch.exp(
        new_log_probs - old_log_probs
    )

    print("\n===== Probability Test =====")

    print(
        "Log Prob Max Error:",
        (new_log_probs - old_log_probs).abs().max().item(),
    )

    print("Ratio Mean:", ratio.mean().item())
    print("Ratio Min:", ratio.min().item())
    print("Ratio Max:", ratio.max().item())
    print("Entropy Mean:", entropy.mean().item())

    assert torch.isfinite(new_log_probs).all()
    assert torch.isfinite(entropy).all()

    assert torch.allclose(
        ratio,
        torch.ones_like(ratio),
        atol=1e-5,
    )

    # エントロピーの勾配確認
    model.zero_grad()

    entropy_loss = -entropy.mean()
    entropy_loss.backward()

    actor_grad_norm = torch.stack([
        param.grad.norm()
        for param in model.actor.parameters()
    ]).norm()

    print("\n===== Gradient Test =====")

    print("Actor Gradient Norm:", actor_grad_norm.item())
    print("Log Std Gradient Norm:", model.log_std.grad.norm().item())

    assert torch.isfinite(actor_grad_norm)
    assert actor_grad_norm.item() > 0

    assert torch.isfinite(model.log_std.grad).all()
    assert model.log_std.grad.norm().item() > 0

    # 極端な行動値に対するテスト
    with torch.no_grad():

        extreme_actions = torch.full_like(
            raw_actions,
            100.0,
        )

        extreme_actions[:, ::2] = -100.0

        distribution = model.get_distribution(
            observations
        )

        extreme_log_probs = model.compute_log_probs(
            distribution,
            extreme_actions,
        )

    print("\n===== Numerical Stability Test =====")

    print(
        "Extreme Log Probs Finite:",
        torch.isfinite(extreme_log_probs).all().item(),
    )

    assert torch.isfinite(extreme_log_probs).all()

    # 決定論的推論
    with torch.no_grad():

        deterministic_actions = (
            model.get_deterministic_actions(
                observations
            )
        )

    print("\n===== Deterministic Action Test =====")

    print("Action Min:", deterministic_actions.min().item())
    print("Action Max:", deterministic_actions.max().item())

    assert torch.isfinite(deterministic_actions).all()
    assert deterministic_actions.abs().max().item() <= 1.0

    # 旧方式との互換性確認
    legacy_model = ActorCritic(
        policy_type="gaussian",
    ).to(device)

    legacy_model.load_state_dict(
        model.state_dict()
    )

    with torch.no_grad():

        legacy_actions = (
            legacy_model.get_deterministic_actions(
                observations
            )
        )

        legacy_mean = legacy_model.get_action_mean(
            observations
        )

    assert torch.equal(legacy_actions, legacy_mean)

    print("\n===== Compatibility Test =====")

    print("Legacy Policy Compatible: True")

    print("\nAll Tests Passed!")


if __name__ == "__main__":
    main()