"""Check batched CUDA terrain, contacts and terminal state in a four-environment scene."""

import argparse
import math
import sys
from dataclasses import asdict, replace
from pathlib import Path

import genesis as gs
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream/examples/locomotion"))
from go2_env import Go2Env
from go2_terrain import add_terrain_arguments, terrain_from_args
from go2_train import get_cfgs


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    add_terrain_arguments(parser)
    terrain = terrain_from_args(parser.parse_args())
    env_cfg, obs_cfg, reward_cfg, command_cfg = get_cfgs()
    env_cfg["terrain"] = asdict(terrain)
    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=1)
    env = Go2Env(4, env_cfg, obs_cfg, reward_cfg, command_cfg, collect_step_state=True)
    obs = env.reset()["policy"]
    assert obs.shape == (4, 45) and obs.is_cuda and env.num_actions == 12
    torch.testing.assert_close(env.robot.get_pos(), env.init_base_pos.expand(4, -1))
    torch.testing.assert_close(env.robot.get_quat(), env.init_base_quat.expand(4, -1))
    spawn_height = env.robot.get_pos()[:, 2] - env._ground_height(env.robot.get_pos()[:, :2])
    torch.testing.assert_close(spawn_height, torch.full_like(spawn_height, env_cfg["base_init_pos"][2]))

    if terrain.kind == "slope":
        xy = obs.new_tensor(((0.0, 0.0), (2.0, 0.0), (4.0, 0.0), (6.0, 0.0)))
        torch.testing.assert_close(env._ground_height(xy), xy[:, 0] * math.tan(terrain.slope_rad))
    if terrain.kind == "rough":
        grid = terrain.heights_m()
        np.testing.assert_array_equal(grid, terrain.heights_m())
        if terrain.rough_amplitude_m:
            assert not np.array_equal(grid, replace(terrain, seed=terrain.seed + 1).heights_m())
        print(f"Rough grid min/max: {grid.min():.5f}, {grid.max():.5f} m")

    # Step the scene directly so contact data is read before any environment reset.
    env.robot.control_dofs_position(env.default_dof_pos[env.actions_dof_idx].expand(4, -1), slice(6, 18))
    peak_contacts = torch.zeros(4, device=obs.device, dtype=torch.int64)
    for _ in range(30):
        env.scene.step()
        contacts = env.robot.get_contacts(with_entity=env.ground)
        count = contacts["valid_mask"].sum(dim=1)
        peak_contacts = torch.maximum(peak_contacts, count)
    assert (peak_contacts > 0).all() and not env.scene.get_error_envs_mask().any()

    # Arrange one nominal pose, one fall, one timeout, and one edge case in the same batch.
    env.reset()
    qpos = env.init_qpos.repeat(4, 1)
    half_angle = -terrain.slope_rad / 2.0
    qpos[:, 3:7] = obs.new_tensor((math.cos(half_angle), 0.0, math.sin(half_angle), 0.0))
    qpos[1, 3:7] = obs.new_tensor((math.cos(0.2), math.sin(0.2), 0.0, 0.0))
    if terrain.kind != "flat":
        qpos[3, 0] = terrain.x_bounds[1] - 0.25
    qpos[:, 2] = env._ground_height(qpos[:, :2]) + 0.9
    env.robot.set_qpos(qpos, zero_velocity=True)
    env.episode_length_buf[2] = env.max_episode_length
    obs, rewards, dones, infos = env.step(obs.new_zeros((4, 12)))
    state = infos["step_state"]
    assert dones.tolist() == [False, True, True, terrain.kind != "flat"]
    assert state["tilt_limit"].tolist() == [False, True, False, False]
    assert infos["time_outs"].tolist() == [0.0, 0.0, 1.0, 0.0]
    assert state["outside_terrain"].tolist() == [False, False, False, terrain.kind != "flat"]
    assert not state["scene_error"].any()
    assert torch.isfinite(obs["policy"]).all() and torch.isfinite(rewards).all()
    assert (state["base_height"] > 0.85).all()
    torch.testing.assert_close(
        env._reward_base_height(), (state["base_height"] - reward_cfg["base_height_target"]).square()
    )
    assert state["termination_euler"][0, 1].abs() < 0.1
    torch.testing.assert_close(env.base_pos[dones], env.init_base_pos.expand(int(dones.sum()), -1))
    assert (state["body_vel"][dones].norm(dim=1) > 0).all()
    assert not env.base_lin_vel[dones].any()
    print(f"{terrain.kind}: {torch.cuda.get_device_name(gs.device)}, peak contacts {peak_contacts.tolist()}")
    print(f"roll/pitch: {state['world_euler'][:, :2].tolist()}, resets: {dones.tolist()}, checks passed")


if __name__ == "__main__":
    main()
