import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv
from models.actor_critic import ActorCritic
from algorithms.rollout_buffer import RolloutBuffer
from algorithms.ppo import PPO


def main():

    device = torch.device("cuda:0")

    num_envs = 4
    num_steps = 24

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境
    env = QuadrupedEnv(
        num_envs=num_envs,
        device=device,
        show_viewer=False,
    )

    # Actor-Criticネットワーク
    model = ActorCritic(
        num_obs=env.num_obs,
        num_actions=env.num_actions,
    ).to(device)

    # Rollout Buffer
    buffer = RolloutBuffer(
        num_steps=num_steps,
        num_envs=num_envs,
        num_obs=env.num_obs,
        num_actions=env.num_actions,
        device=device,
    )

    # PPO
    ppo = PPO(
        actor_critic=model,
        clip_param=0.2,
        value_loss_coef=0.5,
        entropy_coef=0.01,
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
        gamma=0.99,
        gae_lambda=0.95,
    )

    # Advantageの正規化
    buffer.normalize_advantages()

    # 経験データをまとめる
    batch_observations = buffer.observations.reshape(
        -1, env.num_obs
    )

    batch_actions = buffer.actions.reshape(
        -1, env.num_actions
    )

    batch_log_probs = buffer.log_probs.reshape(-1)

    batch_advantages = buffer.advantages.reshape(-1)

    batch_returns = buffer.returns.reshape(-1)

    print("===== Batch Information =====")

    print("Observations:", batch_observations.shape)
    print("Actions:", batch_actions.shape)
    print("Log Probs:", batch_log_probs.shape)
    print("Advantages:", batch_advantages.shape)
    print("Returns:", batch_returns.shape)

    # 更新前のパラメータを保存
    parameters_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    # 更新前の損失を計算
    with torch.no_grad():

        _, loss_before = ppo.compute_loss(
            observations=batch_observations,
            actions=batch_actions,
            old_log_probs=batch_log_probs,
            advantages=batch_advantages,
            returns=batch_returns,
        )

    print("\n===== Loss Before Update =====")

    for name, value in loss_before.items():
        print(f"{name}: {value.item():.6f}")

    # パラメータの更新
    update_info = ppo.update(
        observations=batch_observations,
        actions=batch_actions,
        old_log_probs=batch_log_probs,
        advantages=batch_advantages,
        returns=batch_returns,
    )

    print("\n===== Gradient Information =====")

    print(
        "Gradient Norm Before Clipping:",
        update_info["grad_norm"].item(),
    )

    # パラメータの変化量を保存
    parameter_changes = {
        "actor": 0.0,
        "critic": 0.0,
        "log_std": 0.0,
    }

    print("\n===== Parameter Changes =====")

    for name, param in model.named_parameters():

        difference = (
            param.detach()
            - parameters_before[name]
        ).abs().max().item()

        print(f"{name}: {difference:.8f}")

        if name.startswith("actor."):
            group = "actor"

        elif name.startswith("critic."):
            group = "critic"

        else:
            group = "log_std"

        parameter_changes[group] = max(
            parameter_changes[group],
            difference,
        )

    # 更新後の損失を計算
    with torch.no_grad():

        _, loss_after = ppo.compute_loss(
            observations=batch_observations,
            actions=batch_actions,
            old_log_probs=batch_log_probs,
            advantages=batch_advantages,
            returns=batch_returns,
        )

    print("\n===== Loss After Update =====")

    for name, value in loss_after.items():
        print(f"{name}: {value.item():.6f}")

    # 計算結果の検証
    assert torch.isfinite(
        update_info["grad_norm"]
    ).item()

    assert update_info["grad_norm"].item() > 0.0

    for param in model.parameters():

        assert torch.isfinite(param).all().item()

        assert param.grad is not None

        assert torch.isfinite(param.grad).all().item()

    for value in loss_after.values():

        assert torch.isfinite(value).all().item()

    assert parameter_changes["actor"] > 0.0
    assert parameter_changes["critic"] > 0.0
    assert parameter_changes["log_std"] > 0.0

    print("\n===== Validation =====")

    print("All Gradients Finite: True")
    print("All Parameters Finite: True")
    print("Actor Updated: True")
    print("Critic Updated: True")
    print("Log Std Updated: True")
    print("All Tests Passed!")


if __name__ == "__main__":

    main()