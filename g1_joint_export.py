"""Export a yaw-scaled joint actor and compare it on a fixed sequence of MjLab observations."""
import argparse
from dataclasses import asdict, fields
from hashlib import sha256
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import torch
from mjlab.rl.exporter_utils import attach_metadata_to_onnx, get_base_metadata
from mjlab.tasks.registry import load_runner_cls

from g1_closed_loop_eval import command_slice
from g1_commands import JointVelocityCommandCfg
from g1_eval import (DEVICE, TASK, ManagerBasedRlEnv, RslRlVecEnvWrapper,
                     fixed_command_config, load_reference_policy, load_rl_cfg)
from g1_rewards import mode_phase, scaled_commands

SEGMENTS = [
    ("stand", 0, 0), ("step", 0, 0), ("spin_left", 0, .25), ("spin_right", 0, -.25),
    ("forward", .3, 0), ("forward_left", .3, .25), ("forward_recenter", .3, 0),
    ("stop", 0, 0), ("backward_restart", -.3, 0), ("backward_right", -.3, -.25),
    ("backward_recenter", -.3, 0), ("stop_again", 0, 0),
]


@torch.inference_mode()
def verify(raw, env, actor, reference):
    raw.common_step_counter = 0
    raw.reset(seed=77)
    term = raw.command_manager.get_term("twist")
    term.time_left.fill_(100)
    results = {}
    for name, vx, wz in SEGMENTS:
        moving = bool(vx or wz or name == "step")
        if name == "stand" or term.is_standing_env[0]:
            term.phase_start[0] = raw.common_step_counter
        term.is_standing_env[0] = not moving
        term.in_place[0] = moving and vx == 0
        term.command[0] = torch.tensor([vx, 0, wz], device=DEVICE)
        obs = env.get_observations().clone(recurse=False)
        obs["actor"] = raw.observation_manager.compute_group("actor", update_history=True)
        expected = torch.tensor([[vx, 0, wz / 25]], device=DEVICE)
        max_error = 0.
        for tick in range(50):
            torch.testing.assert_close(obs["actor"][:, command_slice(raw)], expected)
            actions = actor(obs)
            exported = reference(obs)
            torch.testing.assert_close(exported, actions, rtol=0., atol=1e-5)
            max_error = max(max_error, (exported - actions).abs().max().item())
            obs, _, done, _ = env.step(actions)
            if done.any():
                raise RuntimeError(f"Episode ended during {name} at step {tick + 1}")
        results[name] = max_error
    return results


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("output_dir", type=Path)
    args = parser.parse_args()
    cfg = fixed_command_config((0, 0, 0))
    uniform = cfg.commands["twist"]
    cfg.commands["twist"] = JointVelocityCommandCfg(
        **{f.name: getattr(uniform, f.name) for f in fields(uniform)}, turns=True)
    for group in cfg.observations.values():
        group.terms["phase"].func = mode_phase
        group.terms["command"].func = scaled_commands
        group.terms["command"].params["yaw_scale"] = 25.
    cfg.scene.num_envs = 1
    cfg.seed = 77
    raw = ManagerBasedRlEnv(cfg, device=DEVICE)
    try:
        rl = load_rl_cfg(TASK)
        env = RslRlVecEnvWrapper(raw, clip_actions=rl.clip_actions)
        runner = load_runner_cls(TASK)(env, asdict(rl), device=DEVICE)
        runner.load(str(args.checkpoint), load_cfg={"actor": True}, strict=True, map_location=DEVICE)
        actor = runner.get_inference_policy(device=DEVICE)
        args.output_dir.mkdir(parents=True, exist_ok=True)
        with TemporaryDirectory(dir=args.output_dir) as tmp:
            model = Path(tmp) / f"{args.checkpoint.stem}.onnx"
            runner.export_policy_to_onnx(tmp, model.name)
            digest = sha256(args.checkpoint.read_bytes()).hexdigest()
            metadata = get_base_metadata(raw, args.checkpoint.parent.name)
            metadata.update(checkpoint_sha256=digest, yaw_command_input_divisor="25")
            attach_metadata_to_onnx(str(model), metadata)
            results = verify(raw, env, actor, load_reference_policy(str(model), raw))
            report = dict(checkpoint=str(args.checkpoint), checkpoint_sha256=digest,
                          onnx_sha256=sha256(model.read_bytes()).hexdigest(), seed=77,
                          steps_per_segment=50, action_dim=raw.action_manager.total_action_dim,
                          atol=1e-5, segment_max_abs_error=results)
            model.replace(args.output_dir / model.name)
            (args.output_dir / f"{model.stem}-parity.json").write_text(json.dumps(report, indent=2) + "\n")
            print("Maximum absolute action error:", max(results.values()))
    finally:
        raw.close()


if __name__ == "__main__":
    main()
