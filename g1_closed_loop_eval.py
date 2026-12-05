"""Compare two G1 Actors on scripted start, stop and restart sequences in MjLab."""

import argparse
import hashlib
import json
from math import atan2, cos, prod, sin
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg

from g1_arm_stability_probe import load_policy
from g1_eval import DEVICE, TASK, TRACKING_MAE_LIMITS, fixed_command_config

WALK_STOP = (("walk", 0.30, 3.0), ("stop", 0.0, 4.0),
             ("restart", 0.50, 3.0), ("stop_again", 0.0, 4.0))
PROTOCOLS = {"stand_first": (("stand", 0.0, 2.0), *WALK_STOP), "walk_first": WALK_STOP}
STOP_SPEED_LIMIT = 0.12
STOP_DRIFT_LIMIT = 0.15


def command_slice(raw):
    manager = raw.observation_manager
    index = manager.active_terms["actor"].index("command")
    dims = manager.group_obs_term_dim["actor"]
    start = sum(prod(dim) for dim in dims[:index])
    return slice(start, start + prod(dims[index]))


def state(robot, arm_joint_ids, ankles):
    data = robot.data
    delta = data.body_link_pos_w[0, ankles[0], :2] - data.body_link_pos_w[0, ankles[1], :2]
    yaw = data.heading_w[0]
    width = (delta[1] * yaw.cos() - delta[0] * yaw.sin()).abs()
    return torch.cat((data.root_link_pos_w[0, :2], data.heading_w[:1],
                      data.root_link_lin_vel_b[0, :2], data.root_link_ang_vel_b[0, 2:3],
                      data.root_link_lin_vel_w[0, :2],
                      data.joint_vel[0, arm_joint_ids].square().mean().reshape(1), width.reshape(1)))


def measure(samples, expected, duration, step_dt, complete):
    first, last = samples[0], samples[-1]
    tail_index = round(1.0 / step_dt)
    tail = samples[tail_index:]
    dx, dy, yaw_delta = (last[:3] - first[:3]).tolist()
    heading = first[2].item()
    result = {
        "duration_s": duration,
        "ankle_width_start_m": first[9].item(),
        "ankle_width_last_half_second_m": samples[-round(0.5 / step_dt):, 9].mean().item(),
        "completed": complete,
        "forward_m": dx * cos(heading) + dy * sin(heading),
        "lateral_m": -dx * sin(heading) + dy * cos(heading),
        "yaw_change_deg": atan2(sin(yaw_delta), cos(yaw_delta)) * 180.0 / torch.pi,
        "mae_after_1s": None,
        "mean_vx_after_1s": None,
        "mean_horizontal_speed_after_1s": None,
        "tail_xy_displacement_m": None,
        "arm_joint_speed_rms_rad_s_after_1s": None,
        "passed": False,
    }
    if len(tail) == 0:
        return result
    mae = (tail[:, 3:6] - expected).abs().mean(0).tolist()
    horizontal_speed = tail[:, 6:8].norm(dim=1).mean().item()
    tail_drift = (tail[-1, :2] - tail[0, :2]).norm().item()
    passed = all(error <= limit for error, limit in zip(mae, TRACKING_MAE_LIMITS, strict=True))
    if expected[0].item() == 0:
        passed = passed and horizontal_speed <= STOP_SPEED_LIMIT and tail_drift <= STOP_DRIFT_LIMIT
    result.update(mae_after_1s=mae, mean_vx_after_1s=tail[:, 3].mean().item(),
                  mean_horizontal_speed_after_1s=horizontal_speed,
                  tail_xy_displacement_m=tail_drift,
                  arm_joint_speed_rms_rad_s_after_1s=tail[:, 8].mean().sqrt().item(),
                  passed=complete and passed)
    return result


def run_episode(env, policy, seed, protocol):
    raw = env.unwrapped
    raw.common_step_counter = 0
    raw.reset(seed=seed)
    robot = raw.scene["robot"]
    ankles = [robot.find_bodies(side + "_ankle_roll_link")[0][0] for side in ("left", "right")]
    action_term = raw.action_manager.get_term("joint_pos")
    arm_joint_ids = [i for i, name in zip(action_term.target_ids, action_term.target_names, strict=True)
                     if any(part in name for part in ("shoulder", "elbow", "wrist"))]
    if len(arm_joint_ids) != 14:
        raise ValueError("Expected 14 arm joints for the G1 Actor")
    twist_term = raw.command_manager.get_term("twist")
    twist = twist_term.command
    actor_command = command_slice(raw)
    elapsed = 0
    segments = {}
    reason = "horizon"
    for label, speed, duration in protocol:
        expected = twist.new_tensor([speed, 0.0, 0.0])
        twist[0].copy_(expected)
        twist_term.time_left.fill_(60.0)
        twist_term.is_standing_env.fill_(speed == 0.0)
        # The wrapper returns the previous step's cached observations. Recompute
        # the Actor group so command and phase change together at the boundary.
        observations = env.get_observations().clone(recurse=False)
        observations["actor"] = raw.observation_manager.compute_group("actor", update_history=True)
        samples = [state(robot, arm_joint_ids, ankles)]
        for index in range(round(duration / raw.step_dt)):
            observed = observations["actor"][0, actor_command]
            if not torch.allclose(observed, expected, rtol=0, atol=1e-6):
                raise RuntimeError(
                    f"{label} step {index}: observed {observed.tolist()}, expected {expected.tolist()}, "
                    f"command {twist[0].tolist()}, resampling in {twist_term.time_left.item():.3f}s"
                )
            action = policy(observations)
            if not torch.isfinite(action).all().item():
                raise RuntimeError(f"Non-finite action at seed {seed}, step {elapsed}")
            observations, _, done, _ = env.step(action)
            elapsed += 1
            if done.item():
                fell = raw.termination_manager.get_term("fell_over").item()
                reason = "fell_over" if fell else "other_termination"
                break
            samples.append(state(robot, arm_joint_ids, ankles))
        segments[label] = measure(torch.stack(samples), expected, (len(samples) - 1) * raw.step_dt,
                                  raw.step_dt, reason == "horizon")
        if reason != "horizon":
            break
    return {"end_reason": reason, "elapsed_s": elapsed * raw.step_dt, "segments": segments}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("baseline", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seeds", type=int, nargs="+", default=[71, 72, 73, 74, 75])
    parser.add_argument("--with-backward", action="store_true")
    args = parser.parse_args()
    protocols = dict(PROTOCOLS)
    if args.with_backward:
        protocols["reverse_restart"] = (("stand", 0.0, 2.0), ("forward", 0.5, 3.0),
                                        ("stop", 0.0, 4.0), ("backward", -0.5, 3.0),
                                        ("stop_again", 0.0, 4.0), ("restart", 0.3, 3.0))
    checkpoints = {"baseline": args.baseline.resolve(strict=True),
                   "candidate": args.candidate.resolve(strict=True)}
    results = {name: {} for name in checkpoints}
    rl_cfg = load_rl_cfg(TASK)
    cfg = fixed_command_config((0.0, 0.0, 0.0))
    # Keep the episode clock and gait phase continuous across scripted commands.
    cfg.commands["twist"].resampling_time_range = (60.0, 60.0)
    for seed in args.seeds:
        cfg.seed = seed
        raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
        try:
            env = RslRlVecEnvWrapper(raw, clip_actions=rl_cfg.clip_actions)
            for name, checkpoint in checkpoints.items():
                policy = load_policy(checkpoint, env, rl_cfg)
                with torch.inference_mode():
                    results[name][seed] = {label: run_episode(env, policy, seed, protocol)
                                           for label, protocol in protocols.items()}
                for label, episode in results[name][seed].items():
                    print(name, seed, label, episode["end_reason"], episode["elapsed_s"],
                          {key: data["passed"] for key, data in episode["segments"].items()}, flush=True)
        finally:
            raw.close()
    report = {
        "task": TASK, "seeds": args.seeds, "protocols": protocols,
        "tracking_mae_limits": TRACKING_MAE_LIMITS,
        "stop_horizontal_speed_limit_m_s": STOP_SPEED_LIMIT,
        "stop_tail_displacement_limit_m": STOP_DRIFT_LIMIT,
        "checkpoints": {name: {"path": str(path), "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
                        for name, path in checkpoints.items()},
        "results": results,
    }
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")


if __name__ == "__main__":
    main()
