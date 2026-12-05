"""Compare arm and whole-body policy action stability on fixed G1 episodes."""

import argparse
import json
from dataclasses import asdict
from pathlib import Path

import torch
from mjlab.envs import ManagerBasedRlEnv
from mjlab.rl import RslRlVecEnvWrapper
from mjlab.tasks.registry import load_rl_cfg, load_runner_cls
from mjlab.utils.lab_api.math import quat_apply_inverse

import src.tasks  # noqa: F401

from g1_eval import DEVICE, HORIZON_S, TASK, fixed_command_config, load_reference_policy


SEEDS = (71, 72, 73)
COMMAND = (0.50, 0.0, 0.0)


def load_policy(checkpoint: Path, env, rl_cfg):
  if checkpoint.suffix == ".onnx":
    return load_reference_policy(checkpoint, env.unwrapped)
  runner_cls = load_runner_cls(TASK)
  assert runner_cls is not None
  runner = runner_cls(env, asdict(rl_cfg), device=DEVICE)
  runner.load(str(checkpoint), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
  return runner.get_inference_policy(device=DEVICE)


def summarize(values: torch.Tensor, indices: list[int]) -> dict[str, float]:
  selected = values[:, indices]
  return {
      "action_rms": selected.square().mean().sqrt().item(),
      "action_std": selected.std(unbiased=False).item(),
      "action_delta_rms": selected.diff(dim=0).square().mean().sqrt().item(),
  }


def run_episode(checkpoint: Path, seed: int, rl_cfg) -> dict:
  cfg = fixed_command_config(COMMAND)
  cfg.seed = seed
  raw = ManagerBasedRlEnv(cfg=cfg, device=DEVICE)
  env = RslRlVecEnvWrapper(raw, clip_actions=rl_cfg.clip_actions)
  try:
    policy = load_policy(checkpoint, env, rl_cfg)
    raw.reset(seed=seed)
    observations = env.get_observations()
    term = raw.action_manager.get_term("joint_pos")
    names = list(term.target_names)
    arm_indices = [i for i, name in enumerate(names) if any(part in name for part in ("shoulder", "elbow", "wrist"))]
    leg_indices = [i for i, name in enumerate(names) if any(part in name for part in ("hip", "knee", "ankle"))]
    torso_indices = [i for i, name in enumerate(names) if "waist" in name]
    robot = raw.scene["robot"]
    arm_joint_ids = torch.as_tensor(term.target_ids, device=DEVICE)[arm_indices]
    (torso_id,), _ = robot.find_bodies("torso_link")
    steps = round(HORIZON_S / raw.step_dt)
    actions = []
    motion = []
    done_reason = "horizon"
    with torch.inference_mode():
      for step in range(steps):
        action = policy(observations)
        if env.clip_actions is not None:
          action = action.clamp(-env.clip_actions, env.clip_actions)
        actions.append(action[0].detach().cpu())
        observations, _, done, _ = env.step(action)
        if done.item():
          done_reason = "fell_over" if raw.termination_manager.get_term("fell_over").item() else "timeout"
          break
        if (step + 1) * raw.step_dt > 0.2:
          data = robot.data
          torso_quat = data.body_link_quat_w[0, torso_id]
          torso_gravity = quat_apply_inverse(torso_quat, data.gravity_vec_w.reshape(3))
          tilt = torch.acos((-torso_gravity[2]).clamp(-1, 1)).rad2deg()
          horizontal_spin = data.body_link_ang_vel_w[0, torso_id, :2].norm()
          arm_speed_mse = data.joint_vel[0, arm_joint_ids].square().mean()
          motion.append(torch.stack((arm_speed_mse, tilt.square(), horizontal_spin.square())))
    action_tensor = torch.stack(actions)
    action_deltas = action_tensor.diff(dim=0)
    arm_delta_energy = action_deltas[:, arm_indices].square().sum().item()
    total_delta_energy = action_deltas.square().sum().item()
    return {
        "seed": seed,
        "duration_s": len(actions) * raw.step_dt,
        "end_reason": done_reason,
        "joint_names": names,
        "arm_joint_names": [names[i] for i in arm_indices],
        "leg_joint_names": [names[i] for i in leg_indices],
        "torso_joint_names": [names[i] for i in torso_indices],
        "arm": summarize(action_tensor, arm_indices),
        "legs": summarize(action_tensor, leg_indices),
        "torso": summarize(action_tensor, torso_indices),
        "whole_body": summarize(action_tensor, list(range(action_tensor.shape[1]))),
        "motion_after_startup": dict(zip(
            ("arm_joint_speed_rms_rad_s", "torso_tilt_rms_deg", "torso_horizontal_spin_rms_rad_s"),
            torch.stack(motion).mean(dim=0).sqrt().tolist(),
            strict=True,
        )) if motion else None,
        "arm_delta_energy_fraction": arm_delta_energy / total_delta_energy if total_delta_energy else 0.0,
    }
  finally:
    env.close()


def main() -> None:
  parser = argparse.ArgumentParser(description=__doc__)
  parser.add_argument("--checkpoint", type=Path, action="append", required=True)
  parser.add_argument("--output", type=Path, required=True)
  args = parser.parse_args()
  if args.output.exists():
    parser.error(f"Output already exists: {args.output}")
  rl_cfg = load_rl_cfg(TASK)
  result = {
      "task": TASK,
      "command": COMMAND,
      "seeds": list(SEEDS),
      "horizon_s": HORIZON_S,
      "checkpoints": {},
  }
  for checkpoint in args.checkpoint:
    checkpoint = checkpoint.resolve(strict=True)
    episodes = [run_episode(checkpoint, seed, rl_cfg) for seed in SEEDS]
    result["checkpoints"][str(checkpoint)] = {
        "episodes": episodes,
        "mean_arm_delta_energy_fraction": sum(ep["arm_delta_energy_fraction"] for ep in episodes) / len(episodes),
        "mean_arm_action_delta_rms": sum(ep["arm"]["action_delta_rms"] for ep in episodes) / len(episodes),
        "mean_whole_body_action_delta_rms": sum(ep["whole_body"]["action_delta_rms"] for ep in episodes) / len(episodes),
    }
  with args.output.open("x") as output:
    json.dump(result, output, indent=2, allow_nan=False)
    output.write("\n")
  for path, summary in result["checkpoints"].items():
    print(path)
    print("  arm_delta_rms=", round(summary["mean_arm_action_delta_rms"], 6))
    print("  whole_delta_rms=", round(summary["mean_whole_body_action_delta_rms"], 6))
    print("  arm_delta_energy_fraction=", round(summary["mean_arm_delta_energy_fraction"], 4))
  print(f"WROTE {args.output}")


if __name__ == "__main__":
  main()
