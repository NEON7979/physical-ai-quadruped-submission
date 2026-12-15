import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


@torch.no_grad()
def main():

    gs.init(backend=gs.cuda)

    env = QuadrupedEnv(
        num_envs=4,
        device="cuda:0",
        show_viewer=False,
    )

    print("===== Foot Information =====")
    print("Foot Names:", env.foot_link_names)
    print("Foot Indices:", env.foot_link_indices)
    print("Air Time Shape:", env.feet_air_time.shape)
    print("Contact Shape:", env.foot_contacts.shape)

    assert env.feet_air_time.shape == (4, 4)
    assert env.foot_contacts.shape == (4, 4)

    # 接地判定と滞空時間の単体テスト
    print("\n===== Air Time Logic Test =====")

    def set_contacts(contacts):

        forces = torch.zeros(
            (env.num_envs, env.robot.n_links, 3),
            device=env.device,
        )

        forces[:, env.foot_link_indices, 2] = (
            contacts.float() * 30.0
        )

        return forces

    original_method = env.robot.get_links_net_contact_force

    # 実際の物理演算を使ったテスト
    print("\n===== Simulation Test =====")

    actions = torch.zeros(
        (env.num_envs, env.num_actions),
        device=env.device,
    )

    total_air_time_reward = torch.zeros(
        env.num_envs,
        device=env.device,
    )

    for step in range(500):

        # 前半は静止、後半はランダム行動
        if step < 100:
            actions.zero_()
        else:
            actions.uniform_(-1.0, 1.0)

        observations, rewards, dones = env.step(actions)

        air_reward = env.reward_terms["feet_air_time"]

        total_air_time_reward += air_reward

        assert torch.isfinite(rewards).all()
        assert torch.isfinite(env.feet_air_time).all()
        assert torch.isfinite(air_reward).all()
        assert (env.feet_air_time >= 0).all()

        # 終了した環境の滞空時間が初期化されているか
        if dones.any():

            assert (
                env.feet_air_time[dones] == 0
            ).all()

            assert (
                ~env.has_contacted[dones]
            ).all()

        if step in [0, 20, 50, 99, 199, 299, 499]:

            print(f"\n===== Step {step} =====")

            print("Foot Contacts:")
            print(env.foot_contacts)

            print("Feet Air Time:")
            print(env.feet_air_time)

            print("First Contacts:")
            print(env.first_contacts)

            print("Feet Air Time Reward:")
            print(air_reward)

    print("\n===== Total Air Time Reward =====")
    print(total_air_time_reward)

    # リセット処理の確認
    env.reset()

    assert (env.feet_air_time == 0).all()
    assert (~env.foot_contacts).all()
    assert (~env.last_foot_contacts).all()
    assert (~env.has_contacted).all()

    print("\nReset Test Passed!")
    print("All Tests Passed!")


if __name__ == "__main__":
    main()