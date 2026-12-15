import math

import torch
import genesis as gs

from envs.quadruped_env import QuadrupedEnv


# Genesisの初期化
gs.init(backend=gs.cuda)


# 強化学習環境の生成
env = QuadrupedEnv(
    num_envs=4,
    show_viewer=False,
)


# すべての環境を初期状態に戻す
initial_obs = env.reset().clone()


# 環境1のインデックスを生成
fall_ids = torch.tensor(
    [1],
    device=env.device,
)


# X軸周りに90度回転するクォータニオンを生成
angle = math.radians(90.0)

fall_quat = torch.tensor(
    [
        [
            math.cos(angle / 2),
            math.sin(angle / 2),
            0.0,
            0.0,
        ]
    ],
    device=env.device,
)


# 環境1の胴体を傾ける
env.robot.set_quat(
    fall_quat,
    envs_idx=fall_ids,
)


# 環境2を制限時間の直前に設定
env.episode_length_buf[2] = (
    env.max_episode_length - 1
)


# ロボットの状態を更新
env._update_states()


print("===== Before Step =====")

print("Base Quaternion:")
print(env.base_quat)

print("Projected Gravity:")
print(env.projected_gravity)

print("Episode Length:")
print(env.episode_length_buf)


# 行動データを生成
actions = torch.zeros(
    (env.num_envs, env.num_actions),
    device=env.device,
)


# 適用された行動を確認できるように設定
actions[1, :] = 0.5
actions[2, :] = -0.5


# 環境を1ステップ進める
observations, rewards, dones = env.step(actions)


print("\n===== Termination Results =====")

print("Done:")
print(dones)

print("Terminated:")
print(env.terminated_buf)

print("Time Out:")
print(env.time_out_buf)

print("Low Base Height:")
print(env.termination_terms["low_base_height"])

print("Excessive Tilt:")
print(env.termination_terms["excessive_tilt"])


print("\n===== Reset Results =====")

print("Base Position:")
print(env.base_pos)

print("Episode Length:")
print(env.episode_length_buf)

print("Last Actions:")
print(env.last_actions)


# 観測データから重力方向を取得
final_gravity = env.final_obs_buf[:, 6:9]
current_gravity = observations[:, 6:9]


# 観測データから直前の行動を取得
final_actions = env.final_obs_buf[:, 36:48]
current_actions = observations[:, 36:48]


print("\n===== Final Observation Test =====")

print("Final Projected Gravity:")
print(final_gravity)

print("Current Projected Gravity:")
print(current_gravity)

print("Final Actions:")
print(final_actions)

print("Current Actions:")
print(current_actions)


# 期待する終了状態を生成
expected_dones = torch.tensor(
    [False, True, True, False],
    device=env.device,
)

expected_terminated = torch.tensor(
    [False, True, False, False],
    device=env.device,
)

expected_timeouts = torch.tensor(
    [False, False, True, False],
    device=env.device,
)

expected_lengths = torch.tensor(
    [1, 0, 0, 1],
    device=env.device,
)


# 終了条件の判定結果を確認
assert torch.equal(dones, expected_dones)

assert torch.equal(
    env.terminated_buf,
    expected_terminated,
)

assert torch.equal(
    env.time_out_buf,
    expected_timeouts,
)

assert env.termination_terms["excessive_tilt"][1].item()


# エピソード長の更新結果を確認
assert torch.equal(
    env.episode_length_buf,
    expected_lengths,
)


# リセットされた環境のインデックスを生成
reset_ids = torch.tensor(
    [1, 2],
    device=env.device,
)


# 動作を継続した環境のインデックスを生成
keep_ids = torch.tensor(
    [0, 3],
    device=env.device,
)


# リセットされた環境の観測が初期状態に戻っているか確認
assert torch.allclose(
    observations[reset_ids],
    initial_obs[reset_ids],
    atol=1e-5,
)


# 転倒直前の観測に胴体の傾きが保存されているか確認
assert (
    final_gravity[1, 2].item()
    > env.max_tilt_gravity_z
)


# リセット後の胴体が正常な姿勢に戻っているか確認
assert torch.allclose(
    current_gravity[reset_ids],
    initial_obs[reset_ids, 6:9],
    atol=1e-5,
)


# リセット直前の行動が保存されているか確認
assert torch.allclose(
    final_actions,
    actions,
    atol=1e-5,
)


# リセット後の行動が初期化されているか確認
assert torch.allclose(
    current_actions[reset_ids],
    torch.zeros_like(current_actions[reset_ids]),
)


# 終了した環境のリセット前後の観測が異なるか確認
for env_id in [1, 2]:

    assert not torch.allclose(
        env.final_obs_buf[env_id],
        observations[env_id],
    )


# リセットされていない環境の観測が一致するか確認
assert torch.allclose(
    env.final_obs_buf[keep_ids],
    observations[keep_ids],
    atol=1e-5,
)


# 観測と報酬に異常値がないか確認
assert torch.isfinite(observations).all().item()
assert torch.isfinite(env.final_obs_buf).all().item()
assert torch.isfinite(rewards).all().item()


print("\n===== Test Results =====")

print("Fall Termination: PASSED")
print("Timeout Termination: PASSED")
print("Selective Reset: PASSED")
print("Final Observation: PASSED")
print("Current Observation: PASSED")
print("Finite Value Check: PASSED")

print("\nTermination Test: PASSED")