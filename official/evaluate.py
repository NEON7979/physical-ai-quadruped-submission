"""Run a trained Go2 policy on GPU and save terrain evaluation data."""

import argparse
import csv
import json
import math
import pickle
import sys
from dataclasses import asdict
from pathlib import Path
from statistics import fmean

import genesis as gs
import torch
from rsl_rl.runners import OnPolicyRunner

sys.path.insert(0, str(Path(__file__).resolve().parent / "upstream/examples/locomotion"))
from go2_env import Go2Env
from go2_terrain import add_terrain_arguments, terrain_from_args


def evaluate(env, policy, steps, video_path):
    rows = []
    slope = env.terrain.slope_rad
    tangent_x, tangent_z = math.cos(slope), math.sin(slope)
    with torch.inference_mode():
        obs = env.reset()
        previous_x = env.base_pos[0, 0].item()
        if env.camera is not None:
            env.camera.start_recording(str(video_path), fps=25)
        try:
            for step in range(steps):
                obs, _, dones, infos = env.step(policy(obs))
                state = infos["step_state"]
                values = torch.cat((
                    state["pos"][0],
                    state["world_vel"][0],
                    state["body_vel"][0, :1],
                    state["world_euler"][0, :2],
                    state["termination_euler"][0, :2],
                    state["ground_height"][:1],
                    state["base_height"][:1],
                    env.base_pos[0, :1],
                    dones[:1],
                    state["timeout"][:1],
                    state["tilt_limit"][:1],
                    state["outside_terrain"][:1],
                    state["scene_error"][:1],
                )).tolist()
                (x, y, z, world_vx, world_vy, world_vz, body_vx, roll, pitch, ref_roll, ref_pitch,
                 ground_z, base_height, next_x, done, timeout, tilt, outside, scene_error) = values
                # Reasons are mutually exclusive. Preserve the raw flags for simultaneous conditions.
                reason = next((name for flag, name in (
                    (scene_error, "scene_error"), (outside, "terrain_edge"), (tilt, "tilt_limit"),
                    (timeout, "timeout"), (done, "other"),
                ) if flag), "")
                rows.append({
                    "time_s": (step + 1) * env.dt,
                    "world_x_m": x, "world_y_m": y, "base_z_m": z,
                    "ground_z_m": ground_z, "base_height_m": base_height,
                    "body_vx_m_s": body_vx,
                    "world_vx_m_s": world_vx, "world_vy_m_s": world_vy, "world_vz_m_s": world_vz,
                    "terrain_forward_v_m_s": world_vx * tangent_x + world_vz * tangent_z,
                    "world_x_delta_m": x - previous_x,
                    "roll_deg": roll, "pitch_deg": pitch,
                    "terrain_relative_roll_deg": ref_roll, "terrain_relative_pitch_deg": ref_pitch,
                    "reset": bool(done), "reset_reason": reason,
                    "timeout_limit": bool(timeout), "tilt_limit": bool(tilt),
                    "terrain_edge": bool(outside), "scene_error": bool(scene_error),
                })
                previous_x = next_x
        finally:
            if env.camera is not None:
                env.camera.stop_recording()
    return rows


def summarize(rows, command_vx, dt):
    velocity = fmean(row["body_vx_m_s"] for row in rows)
    reasons = [row["reset_reason"] for row in rows]
    falls, timeouts = reasons.count("tilt_limit"), reasons.count("timeout")
    resets = sum(row["reset"] for row in rows)
    duration = len(rows) * dt
    distance = sum(row["world_x_delta_m"] for row in rows)
    steady_velocities = [row["body_vx_m_s"] for row in rows if row["time_s"] > 2.0]
    return {
        "duration_s": duration,
        "steps": len(rows),
        "command_body_vx_m_s": command_vx,
        "mean_body_vx_m_s": velocity,
        "mean_body_vx_error_m_s": velocity - command_vx,
        "body_vx_mae_m_s": fmean(abs(row["body_vx_m_s"] - command_vx) for row in rows),
        "steady_mean_body_vx_m_s": fmean(steady_velocities) if steady_velocities else None,
        "forward_world_x_m": distance,
        "mean_world_vx_m_s_including_reset_time": distance / duration,
        "mean_terrain_forward_v_m_s": fmean(row["terrain_forward_v_m_s"] for row in rows),
        "max_abs_roll_deg": max(abs(row["roll_deg"]) for row in rows),
        "max_abs_pitch_deg": max(abs(row["pitch_deg"]) for row in rows),
        "max_abs_terrain_relative_roll_deg": max(abs(row["terrain_relative_roll_deg"]) for row in rows),
        "max_abs_terrain_relative_pitch_deg": max(abs(row["terrain_relative_pitch_deg"]) for row in rows),
        "resets": resets,
        "timeouts": timeouts,
        "falls_by_tilt_limit": falls,
        "other_resets": resets - falls - timeouts,
        "terrain_edge_resets": reasons.count("terrain_edge"),
        "scene_error_resets": reasons.count("scene_error"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run_dir", type=Path, help="Local training run directory containing cfgs.pkl")
    parser.add_argument("--ckpt", type=int, default=100)
    parser.add_argument("--seconds", type=float, default=20.0)
    parser.add_argument("--seed", type=int, default=1)
    parser.add_argument("--forward-speed", type=float, default=0.5)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--video", action="store_true")
    add_terrain_arguments(parser)
    args = parser.parse_args()
    if not math.isfinite(args.seconds) or round(args.seconds / 0.02) < 1:
        parser.error("--seconds must cover at least one 0.02 s simulation step")
    if not math.isfinite(args.forward_speed) or args.seed < 0:
        parser.error("--forward-speed must be finite and --seed must be nonnegative")
    checkpoint = args.run_dir / f"model_{args.ckpt}.pt"
    if not checkpoint.is_file():
        parser.error(f"Checkpoint missing: {checkpoint}")

    with (args.run_dir / "cfgs.pkl").open("rb") as stream:
        env_cfg, obs_cfg, reward_cfg, command_cfg, train_cfg = pickle.load(stream)
    try:
        terrain = terrain_from_args(args, env_cfg.get("terrain"))
    except ValueError as exc:
        parser.error(str(exc))
    env_cfg["terrain"] = asdict(terrain)
    reward_cfg["reward_scales"] = {}
    command_cfg.update(
        lin_vel_x_range=[args.forward_speed, args.forward_speed], lin_vel_y_range=[0.0, 0.0], ang_vel_range=[0.0, 0.0]
    )
    try:
        args.output.mkdir(parents=True, exist_ok=False)
    except FileExistsError:
        parser.error(f"Output already exists: {args.output}. Choose a new output directory.")

    gs.init(backend=gs.gpu, precision="32", logging_level="warning", seed=args.seed)
    if torch.device(gs.device).type != "cuda":
        raise RuntimeError(f"Evaluation requires CUDA, got {gs.device}.")
    env = Go2Env(1, env_cfg, obs_cfg, reward_cfg, command_cfg, record_video=args.video, collect_step_state=True)
    runner = OnPolicyRunner(env, train_cfg, device=gs.device)
    runner.load(str(checkpoint), load_cfg={"actor": True}, map_location=str(gs.device))
    policy = runner.get_inference_policy(device=gs.device)

    rows = evaluate(env, policy, round(args.seconds / env.dt), args.output / "walk.mp4")
    with (args.output / "telemetry.csv").open("w", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)

    summary = {
        "checkpoint": str(checkpoint),
        "gpu": torch.cuda.get_device_name(gs.device),
        "evaluation_seed": args.seed,
        "terrain": asdict(terrain),
        "terrain_grid_m": terrain.grid_m if terrain.kind != "flat" else None,
        "terrain_bounds_xy_m": [terrain.x_bounds, terrain.y_bounds] if terrain.kind != "flat" else None,
        "terrain_edge_margin_m": terrain.edge_margin_m if terrain.kind != "flat" else None,
        "rough_wavelength_m": terrain.rough_wavelength_m if terrain.kind == "rough" else None,
        "max_collision_pairs": env.max_collision_pairs,
        "tilt_limits_deg": [env_cfg["termination_if_roll_greater_than"], env_cfg["termination_if_pitch_greater_than"]],
        **summarize(rows, args.forward_speed, env.dt),
    }
    report = json.dumps(summary, indent=2, allow_nan=False)
    (args.output / "metrics.json").write_text(report + "\n", encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
