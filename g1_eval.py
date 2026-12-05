"""Compare a local G1 policy checkpoint with zero actions on fixed commands."""

import argparse
import hashlib
import json
from dataclasses import asdict
from itertools import groupby, pairwise
from math import isclose, isfinite, sqrt
from pathlib import Path
from statistics import mean, median

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_env_cfg, load_rl_cfg, load_runner_cls
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

import src.tasks  # noqa: F401  # Registers Unitree configurations.

TASK = "Unitree-G1-Flat"
DEVICE = "cuda:0"
REFERENCE_POLICY = Path(__file__).resolve().parent / (
    "unitree_rl_mjlab/deploy/robots/g1/config/policy/velocity/v0/exported/policy.onnx"
)
SEEDS = (41, 42, 43, 44, 45)
HORIZON_S = 5.0
MAE_AXES = ("vx_m_s", "vy_m_s", "yaw_rad_s")
TRACKING_MAE_LIMITS = (0.15, 0.15, 0.15)
COMMANDS = {
    "stand": (0.0, 0.0, 0.0),
    "forward": (0.5, 0.0, 0.0),
    "backward": (-0.5, 0.0, 0.0),
    "turn": (0.0, 0.0, 0.4),
}


def action_delta_rms(squared_changes, action_dim):
    return sqrt(sum(squared_changes) / (len(squared_changes) * action_dim))


def passes_tracking(episode):
    """Require the full evaluation horizon and bounded MAE on all three axes."""
    return (
        episode["end_reason"] == "horizon"
        and episode["mae"] is not None
        and all(
            isfinite(value) and 0 <= value <= limit
            for value, limit in zip(episode["mae"], TRACKING_MAE_LIMITS, strict=True)
        )
    )


def summarize_swings(contacts, positions, step_dt, first_sample):
    """Summarize complete swings, with positions projected onto the initial heading."""
    durations = []
    advances = []
    lifts = []
    for foot in range(2):
        for planted, group in groupby(enumerate(contacts), key=lambda sample: sample[1][foot]):
            if planted:
                continue
            samples = [index for index, _ in group]
            start, end = samples[0], samples[-1]
            if len(samples) < 2 or start < max(1, first_sample) or end + 1 == len(positions):
                continue
            start_forward, start_height = positions[start - 1][foot]
            land_forward = positions[end + 1][foot][0]
            durations.append(len(samples) * step_dt)
            advances.append(land_forward - start_forward)
            lifts.append(max(positions[index][foot][1] for index in samples) - start_height)
    return {
        "swing_count": len(durations),
        "median_swing_s": median(durations) if durations else None,
        "median_forward_advance_m": median(advances) if advances else None,
        "median_site_height_gain_m": median(lifts) if lifts else None,
    }


def run_episode(env, policy, expected_command, seed, steps, reward_breakdown=False, action_scale=1.0):
    raw = env.unwrapped
    raw.common_step_counter = 0
    raw.reset(seed=seed)
    observations = env.get_observations()
    initial_observations = observations["actor"].clone()
    robot = raw.scene["robot"]
    feet = raw.scene["feet_ground_contact"]
    # The G1 flat task's foot sites and contact channels share left/right order.
    foot_ids = raw.reward_manager.get_term_cfg("foot_clearance").params["asset_cfg"].site_ids
    heading = robot.data.heading_w[0]
    initial_forward = torch.stack((heading.cos(), heading.sin()))
    action_dim = raw.action_space.shape[-1]
    errors = []
    forward_velocities = []
    foot_contacts = []
    foot_positions = []
    squared_action_changes = []
    reason = "horizon"
    return_sum = 0.0
    terminal_step_reward = None
    term_totals = dict.fromkeys(raw.reward_manager.active_terms, 0.0) if reward_breakdown else {}
    reward_scale = raw.step_dt if raw.cfg.scale_rewards_by_dt else 1.0
    for step in range(1, steps + 1):
        command = raw.command_manager.get_command("twist")
        torch.testing.assert_close(command, expected_command, atol=1e-6, rtol=0)
        action = policy(observations) * action_scale
        if not torch.isfinite(action).all().item():
            raise RuntimeError(f"Non-finite action at seed {seed}, step {step}")
        # Match the action-rate reward's inputs before action scale and offset.
        # Measure before step() can reset the previous action on termination.
        applied_action = action
        if env.clip_actions is not None:
            applied_action = action.clamp(-env.clip_actions, env.clip_actions)
        previous_action = raw.action_manager.action
        squared_action_changes.append((applied_action - previous_action).square().sum().item())
        observations, reward, done, _ = env.step(action)
        if not torch.isfinite(reward).all().item():
            raise RuntimeError(f"Non-finite reward at seed {seed}, step {step}")
        if reward_breakdown:
            step_reward = reward.item()
            return_sum += step_reward
            # The public accessor returns weighted rates before dt scaling.
            # Capture the terminating step as well, even though it has no MAE sample.
            contributions = {
                term: values[0] * reward_scale
                for term, values in raw.reward_manager.get_active_iterable_terms(0)
            }
            if not isclose(sum(contributions.values()), step_reward, rel_tol=1e-6, abs_tol=1e-6):
                raise RuntimeError(f"Reward terms do not sum to step reward at seed {seed}, step {step}")
            for term, value in contributions.items():
                term_totals[term] += value
        if done.item():
            if reward_breakdown:
                terminal_step_reward = step_reward
            # MjLab resets ended environments inside step(). The state now
            # belongs to the next episode and must not enter the MAE.
            termination = raw.termination_manager
            if termination.get_term("fell_over").item():
                reason = "fell_over"
            elif termination.time_outs.item():
                reason = "timeout"
            else:
                raise RuntimeError("Unexpected termination condition")
            break
        actual = torch.cat(
            (robot.data.root_link_lin_vel_b[:, :2], robot.data.root_link_ang_vel_b[:, 2:3]),
            dim=1,
        )
        errors.append((actual - command).abs()[0])
        forward_velocities.append(actual[0, 0])
        foot_contacts.append(feet.data.current_contact_time[0] > 0)
        sites = robot.data.site_pos_w[0, foot_ids]
        foot_positions.append(torch.stack((sites[:, :2] @ initial_forward, sites[:, 2]), dim=1))
    abs_error_sum = torch.stack(errors).sum(0).tolist() if errors else [0.0] * 3
    if not all(isfinite(value) for value in abs_error_sum):
        raise RuntimeError(f"Non-finite tracking error at seed {seed}")
    support_fractions = None
    gait = None
    if foot_contacts:
        contacts = torch.stack(foot_contacts)
        support = contacts.sum(dim=-1)
        support_fractions = [(support == count).float().mean().item() for count in range(3)]
        # Drop the first 0.20 s to exclude any airborne reset posture.
        startup_samples = round(0.20 / raw.step_dt)
        contact_samples = contacts.tolist()
        after_startup = contact_samples[startup_samples:]
        if after_startup:
            single_support_runs = [
                sides.index(True)
                for sides, run in groupby(after_startup)
                if sum(sides) == 1 and sum(1 for _ in run) >= 2
            ]
            gait = {
                "airborne_fraction": sum(not any(sides) for sides in after_startup) / len(after_startup),
                "single_support_fraction": sum(sum(sides) == 1 for sides in after_startup) / len(after_startup),
                "alternating_support_switches": sum(a != b for a, b in pairwise(single_support_runs)),
                **summarize_swings(contact_samples, torch.stack(foot_positions).tolist(), raw.step_dt, startup_samples),
            }
    result = {
        "seed": seed,
        "end_reason": reason,
        "duration_s": round(step * raw.step_dt, 6),
        "samples": len(errors),
        "abs_error_sum": abs_error_sum,
        "mae": [value / len(errors) for value in abs_error_sum] if errors else None,
        "mean_vx_m_s": torch.stack(forward_velocities).mean().item() if forward_velocities else None,
        "support_fractions_by_contact_count": support_fractions,
        "gait_after_startup": gait,
        "action_delta_l2_sq_by_step": squared_action_changes,
        "action_delta_rms": action_delta_rms(squared_action_changes, action_dim),
    }
    result["tracking_passed"] = passes_tracking(result)
    if reward_breakdown:
        result["reward"] = {
            "return": return_sum,
            "term_totals": term_totals,
            "terminal_step_reward": terminal_step_reward,
        }
    return initial_observations, result


def fixed_command_config(command):
    cfg = load_env_cfg(TASK, play=True)
    cfg.scene.num_envs = 1
    twist = cfg.commands["twist"]
    assert isinstance(twist, UniformVelocityCommandCfg)
    vx, vy, yaw = command
    twist.ranges = twist.Ranges((vx, vx), (vy, vy), (yaw, yaw))
    twist.heading_command = False
    twist.rel_standing_envs = 0.0
    twist.init_velocity_prob = 0.0
    twist.resampling_time_range = (HORIZON_S + 1.0, HORIZON_S + 1.0)
    return cfg


def scale_joint_targets(cfg, multiplier):
    """Scale policy-to-joint offsets while keeping the default posture."""
    joint_action = cfg.actions["joint_pos"]
    scales = joint_action.scale
    if isinstance(scales, dict):
        joint_action.scale = {name: scale * multiplier for name, scale in scales.items()}
    else:
        joint_action.scale = scales * multiplier


def load_reference_policy(path, raw):
    """Run the repository's ONNX reference policy in the same evaluator."""
    import onnx
    from onnx.reference import ReferenceEvaluator

    model = onnx.load(path)
    onnx.checker.check_model(model)
    metadata = {item.key: item.value for item in model.metadata_props}
    term = raw.action_manager.get_term("joint_pos")
    if metadata["joint_names"].split(",") != list(term.target_names):
        raise RuntimeError("ONNX joint order does not match the environment")
    if metadata["observation_names"].split(",") != raw.observation_manager.active_terms["actor"]:
        raise RuntimeError("ONNX observation order does not match the environment")
    deployed_scale = torch.tensor(
        [float(value) for value in metadata["action_scale"].split(",")], device=DEVICE
    )
    torch.testing.assert_close(deployed_scale, term.scale[0], rtol=0, atol=0.001)
    evaluator = ReferenceEvaluator(model)

    def policy(observations):
        inputs = observations["actor"]
        outputs = evaluator.run(["actions"], {"obs": inputs.cpu().numpy()})[0]
        return torch.as_tensor(outputs, device=inputs.device)

    return policy


def evaluate(checkpoint, command, reward_breakdown=False, action_scales=(1.0,), joint_target_scale=1.0, seeds=SEEDS):
    cfg = fixed_command_config(command)
    if joint_target_scale != 1.0:
        scale_joint_targets(cfg, joint_target_scale)
    rl_cfg = load_rl_cfg(TASK)
    runner_cls = load_runner_cls(TASK)
    assert runner_cls is not None
    by_policy = {"zero": []}
    scaled_policies = {
        ("checkpoint" if scale == 1.0 else f"checkpoint_scale_{scale}"): scale
        for scale in action_scales
    }
    by_policy.update({name: [] for name in scaled_policies})
    expected = torch.tensor([command], device=DEVICE)
    for seed in seeds:
        # Per-seed construction also controls startup randomization. Both
        # policies then get a fresh reset with the same seed.
        cfg.seed = seed
        raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
        env = RslRlVecEnvWrapper(raw, clip_actions=rl_cfg.clip_actions)
        zero = torch.zeros(raw.action_space.shape, device=DEVICE)
        try:
            if checkpoint.suffix == ".onnx":
                actor = load_reference_policy(checkpoint, raw)
            else:
                runner = runner_cls(env, asdict(rl_cfg), device=DEVICE)
                runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
                actor = runner.get_inference_policy(device=DEVICE)
            steps = round(HORIZON_S / raw.step_dt)
            with torch.inference_mode():
                zero_start, zero_result = run_episode(
                    env, lambda _: zero, expected, seed, steps, reward_breakdown
                )
                by_policy["zero"].append(zero_result)
                for name, scale in scaled_policies.items():
                    actor_start, actor_result = run_episode(
                        env, actor, expected, seed, steps, reward_breakdown, action_scale=scale
                    )
                    torch.testing.assert_close(zero_start, actor_start, atol=1e-6, rtol=0)
                    by_policy[name].append(actor_result)
        finally:
            env.close()
    results = {}
    for name, episodes in by_policy.items():
        samples = sum(ep["samples"] for ep in episodes)
        squared_changes = [value for ep in episodes for value in ep["action_delta_l2_sq_by_step"]]
        results[name] = {
            "mae": [
                sum(ep["abs_error_sum"][axis] for ep in episodes) / samples
                for axis in range(3)
            ] if samples else None,
            "samples": samples,
            "mean_duration_s": mean(ep["duration_s"] for ep in episodes),
            "falls": sum(ep["end_reason"] == "fell_over" for ep in episodes),
            "timeouts": sum(ep["end_reason"] == "timeout" for ep in episodes),
            "completed": sum(ep["end_reason"] == "horizon" for ep in episodes),
            "tracking_passed": sum(ep["tracking_passed"] for ep in episodes),
            "action_delta_rms": action_delta_rms(squared_changes, zero.shape[-1]),
            "episodes": episodes,
        }
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path, help="Trusted local .pt checkpoint or repository .onnx policy")
    parser.add_argument("--output", type=Path, required=True)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--command", choices=COMMANDS, action="append",
                          help="Evaluate selected fixed commands (default: all)")
    commands.add_argument("--forward-speed", type=float, action="append",
                          help="Evaluate a custom fixed forward speed in m/s (repeat for several)")
    parser.add_argument("--seed", type=int, action="append", help="Evaluation seed (repeat to use several)")
    parser.add_argument("--reward-breakdown", action="store_true", help="Save each episode's return and reward terms")
    parser.add_argument("--action-scale", type=float, action="append",
                        help="Scale all inference actions (repeat to compare scales, default: 1)")
    parser.add_argument("--joint-target-scale", type=float, default=1.0,
                        help="Multiply the task's action-to-joint-position scale")
    args = parser.parse_args()
    checkpoint = args.checkpoint.resolve(strict=True)
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    scales = args.action_scale if args.action_scale is not None else [1.0]
    if len(scales) != len(set(scales)) or any(not 0 < value <= 1 for value in scales):
        parser.error("Action scales must be distinct and in (0, 1]")
    if not 0 < args.joint_target_scale <= 1:
        parser.error("Joint-target scale must be in (0, 1]")
    if args.forward_speed and any(not isfinite(speed) or speed <= 0 for speed in args.forward_speed):
        parser.error("--forward-speed must be finite and positive")
    seeds = args.seed if args.seed is not None else SEEDS
    if len(seeds) != len(set(seeds)) or any(not 0 <= seed < 2**32 for seed in seeds):
        parser.error("Evaluation seeds must be distinct integers in [0, 2**32)")
    result = {
        "task": TASK,
        "device": DEVICE,
        "checkpoint": str(checkpoint),
        "checkpoint_sha256": hashlib.sha256(checkpoint.read_bytes()).hexdigest(),
        "seeds": seeds,
        "horizon_s": HORIZON_S,
        "mae_axes": MAE_AXES,
        "tracking_mae_limits": dict(zip(MAE_AXES, TRACKING_MAE_LIMITS, strict=True)),
        "checkpoint_action_scales": scales,
        "joint_target_scale": args.joint_target_scale,
        "cases": {},
    }
    cases = {name: COMMANDS[name] for name in args.command or COMMANDS}
    if args.forward_speed:
        cases = {f"forward_{speed}": (speed, 0.0, 0.0) for speed in args.forward_speed}
    for name, command in cases.items():
        policies = evaluate(
            checkpoint, command, args.reward_breakdown, scales, args.joint_target_scale, seeds
        )
        result["cases"][name] = {"command": command, "policies": policies}
        for policy, stats in policies.items():
            print(
                f"RESULT {name}/{policy}: MAE={stats['mae']}; "
                f"falls={stats['falls']}/{len(seeds)}; completed={stats['completed']}/{len(seeds)}; "
                f"tracking passed={stats['tracking_passed']}/{len(seeds)}; "
                f"mean duration={stats['mean_duration_s']:.2f} s"
            )
    with args.output.open("x") as output:
        json.dump(result, output, indent=2, allow_nan=False)
        output.write("\n")


if __name__ == "__main__":
    main()
