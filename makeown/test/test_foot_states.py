import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


# 足先に対応するリンクの取得
def get_foot_link_indices(env):

    foot_link_names = [
        "FL_calf",
        "FR_calf",
        "RL_calf",
        "RR_calf",
    ]

    foot_link_indices = [
        env.robot.get_link(name).idx_local
        for name in foot_link_names
    ]

    return foot_link_indices


# 足先に対応するリンクの状態を取得する
def get_foot_states(env, foot_link_indices):

    # リンクの位置
    link_pos = env.robot.get_links_pos(
        links_idx_local=foot_link_indices,
    )

    # リンクの速度
    link_vel = env.robot.get_links_vel(
        links_idx_local=foot_link_indices,
    )

   # 全リンクに作用する接触力を取得
    all_contact_force = env.robot.get_links_net_contact_force()

    # 足先に対応する4リンクの接触力を抽出
    contact_force = all_contact_force[:, foot_link_indices, :]

    # 接触力の大きさ
    contact_force_norm = torch.norm(
        contact_force,
        dim=-1,
    )

    # 接触状態の暫定判定
    contact = contact_force_norm > 1.0

    return {
        "link_pos": link_pos,
        "link_vel": link_vel,
        "contact_force": contact_force,
        "contact_force_norm": contact_force_norm,
        "contact": contact,
    }


# 取得した状態を表示する
def print_foot_states(step, states):

    print(f"\n===== Step {step} =====")

    print("Link Position:")
    print(states["link_pos"])

    print("Link Position Shape:")
    print(states["link_pos"].shape)

    print("Link Velocity:")
    print(states["link_vel"])

    print("Link Velocity Shape:")
    print(states["link_vel"].shape)

    print("Contact Force:")
    print(states["contact_force"])

    print("Contact Force Norm:")
    print(states["contact_force_norm"])

    print("Contact State:")
    print(states["contact"])


@torch.no_grad()
def main():

    # Genesisの初期化
    gs.init(backend=gs.cuda)

    # 強化学習環境の生成
    env = QuadrupedEnv(
        num_envs=1,
        device=torch.device("cuda:0"),
        show_viewer=False,
    )

    # 環境の初期化
    env.reset()

    # 足先に対応するリンクの取得
    foot_link_indices = get_foot_link_indices(env)

    print("\n===== Foot Link Information =====")
    print("Foot Link Indices:", foot_link_indices)

    # ゼロ行動
    actions = torch.zeros(
        (env.num_envs, env.num_actions),
        device=env.device,
    )

    # シミュレーションループ
    for step in range(500):

        env.step(actions)

        if step in [0, 10, 20, 50, 100, 200, 400, 499]:

            states = get_foot_states(
                env,
                foot_link_indices,
            )

            print_foot_states(step, states)

    print("\nFoot State Test Completed!")


if __name__ == "__main__":
    main()