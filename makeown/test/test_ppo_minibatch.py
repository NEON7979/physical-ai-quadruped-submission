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
    num_mini_batches = 4
    num_epochs = 5

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境
    env = QuadrupedEnv(
        num_envs=num_envs,
        device=device,
        show_viewer=False,
    )

    # Actor-Critic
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
    ppo = PPO(actor_critic=model)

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

    print("===== Training Configuration =====")
    print("Number of Environments:", num_envs)
    print("Rollout Steps:", num_steps)
    print("Total Samples:", num_steps * num_envs)
    print("Mini-batches:", num_mini_batches)
    print("Epochs:", num_epochs)

    # ミニバッチの生成確認
    print("\n===== Mini-batch Information =====")

    batch_count = 0

    for batch in buffer.mini_batch_generator(
        num_mini_batches=num_mini_batches,
        num_epochs=num_epochs,
    ):

        batch_count += 1

        if batch_count == 1:

            for name, value in batch.items():
                print(f"{name}: {value.shape}")

    print("Generated Mini-batches:", batch_count)

    # 更新前のパラメータを保存
    parameters_before = {
        name: param.detach().clone()
        for name, param in model.named_parameters()
    }

    # ミニバッチ学習
    update_info = ppo.update_from_buffer(
        buffer=buffer,
        num_mini_batches=num_mini_batches,
        num_epochs=num_epochs,
    )

    print("\n===== Training Results =====")

    for name, value in update_info.items():

        if name == "num_updates":
            print(f"{name}: {value}")

        else:
            print(f"{name}: {value.item():.6f}")

    # パラメータの変化を確認
    parameter_changes = {
        "actor": 0.0,
        "critic": 0.0,
        "log_std": 0.0,
    }

    for name, param in model.named_parameters():

        difference = (
            param.detach() - parameters_before[name]
        ).abs().max().item()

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

        assert torch.isfinite(param).all().item()

    print("\n===== Parameter Changes =====")

    for name, value in parameter_changes.items():

        print(f"{name}: {value:.8f}")

        assert value > 0.0

    # 学習結果の検証
    expected_updates = num_mini_batches * num_epochs

    assert batch_count == expected_updates

    assert update_info["num_updates"] == expected_updates

    for name, value in update_info.items():

        if name != "num_updates":
            assert torch.isfinite(value).all().item()

    print("\n===== Validation =====")
    print("Mini-batch Count Correct: True")
    print("Update Count Correct: True")
    print("All Parameters Finite: True")
    print("All Training Metrics Finite: True")
    print("Actor Updated: True")
    print("Critic Updated: True")
    print("Log Std Updated: True")
    print("All Tests Passed!")


if __name__ == "__main__":
    main()