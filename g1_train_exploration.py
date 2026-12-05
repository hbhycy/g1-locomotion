"""Train the G1 velocity baseline with a chosen initial exploration std."""

import argparse
from dataclasses import fields, replace
from math import isfinite
from pathlib import Path
from re import escape

import torch
from mjlab.actuator import DelayedActuator, DelayedActuatorCfg
from mjlab.envs.mdp import dr
from mjlab.managers.event_manager import EventTermCfg, requires_model_fields
from mjlab.managers.scene_entity_config import SceneEntityCfg
from mjlab.managers.reward_manager import RewardTermCfg
from mjlab.tasks.velocity.mdp import UniformVelocityCommandCfg

from g1_commands import EndpointVelocityCommandCfg, InPlaceCommandCfg, JointVelocityCommandCfg
from g1_eval import COMMANDS, TASK
from g1_rewards import (
    ModePosture, StandingWidth, in_place_speed, in_place_drift, mode_phase, moving_foot_slip, scaled_commands,
    arm_action_rate_l2,
    fast_speed_tracking,
    feet_gait_both_match,
    feet_gait_load_transfer,
    feet_swing_clearance,
    step_mid_swing_support,
    yaw_rate_error_l2,
    stand_still_with_velocity,
)
from scripts.train import TrainConfig, launch_training


@requires_model_fields("actuator_forcerange")
def sim2real_effort_limits(
    env,
    env_ids,
    effort_limit_range,
    asset_cfg=SceneEntityCfg("robot"),
    operation="scale",
    distribution="uniform",
) -> None:
    """Randomize MuJoCo force limits while accepting delayed actuators."""
    asset = env.scene[asset_cfg.name]
    if env_ids is None:
        env_ids = torch.arange(env.num_envs, device=env.device, dtype=torch.int)
    else:
        env_ids = env_ids.to(env.device, dtype=torch.int)
    actuators = asset.actuators[asset_cfg.actuator_ids]
    if not isinstance(actuators, list):
        actuators = [actuators]
    default_forcerange = env.sim.get_default_field("actuator_forcerange")
    for actuator in actuators:
        if isinstance(actuator, DelayedActuator):
            actuator = actuator.base_actuator
        ctrl_ids = actuator.global_ctrl_ids
        samples = torch.empty(
            (len(env_ids), len(ctrl_ids)), device=env.device
        ).uniform_(*effort_limit_range)
        env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 0] = (
            default_forcerange[ctrl_ids, 0] * samples
        )
        env.sim.model.actuator_forcerange[env_ids[:, None], ctrl_ids, 1] = (
            default_forcerange[ctrl_ids, 1] * samples
        )


def apply_sim2real_profile(cfg, *, observation_delay_max: int, actuator_delay_max: int) -> None:
    """Add bounded sensing and actuator variation used for real-platform preparation.

    The policy interface stays unchanged. Sensor delays are sampled at the policy
    rate, while actuator delays are sampled at the physics rate by mjlab's
    delayed-actuator wrapper. Gain and effort randomization are reset per
    environment so the policy sees a family of plausible low-level responses.
    """
    if observation_delay_max < 0 or actuator_delay_max < 0:
        raise ValueError("sim2real delay limits must be nonnegative")

    sensor_terms = ("base_ang_vel", "projected_gravity", "joint_pos", "joint_vel")
    for group_name in ("actor", "critic"):
        terms = cfg.env.observations[group_name].terms
        for term_name in sensor_terms:
            term = terms[term_name]
            term.delay_min_lag = 0
            term.delay_max_lag = observation_delay_max
            term.delay_hold_prob = 0.15
            term.delay_update_period = 1

    robot_cfg = cfg.env.scene.entities["robot"]
    if actuator_delay_max:
        robot_cfg.articulation.actuators = tuple(
            DelayedActuatorCfg(
                base_cfg=actuator,
                delay_target="position",
                delay_min_lag=0,
                delay_max_lag=actuator_delay_max,
                delay_hold_prob=0.15,
                delay_update_period=5,
            )
            for actuator in robot_cfg.articulation.actuators
        )

    robot_asset = SceneEntityCfg("robot")
    cfg.env.events["sim2real_pd_gains"] = EventTermCfg(
        func=dr.pd_gains,
        mode="startup",
        params={
            "asset_cfg": robot_asset,
            "kp_range": (0.85, 1.15),
            "kd_range": (0.85, 1.15),
            "operation": "scale",
        },
    )
    cfg.env.events["sim2real_effort_limits"] = EventTermCfg(
        func=sim2real_effort_limits,
        mode="startup",
        params={
            "asset_cfg": robot_asset,
            "effort_limit_range": (0.90, 1.10),
            "operation": "scale",
        },
    )
    if actuator_delay_max:
        cfg.env.events["sim2real_actuator_delay"] = EventTermCfg(
            func=dr.sync_actuator_delays,
            mode="reset",
            params={"asset_cfg": robot_asset, "lag_range": (0, actuator_delay_max)},
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--initial-std", type=float, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--run-name", required=True)
    parser.add_argument("--iterations", type=int, default=400, help="Number of PPO updates")
    parser.add_argument("--linear-tracking-weight", type=float)
    parser.add_argument("--angular-tracking-weight", type=float)
    parser.add_argument("--yaw-rate-penalty", type=float, default=0.0,
                        help="Weight magnitude for a squared yaw-rate error penalty")
    parser.add_argument("--fast-yaw-multiplier", type=float, default=1.0,
                        help="Multiplier of the yaw error penalty at 1 m/s (ramps from 0.5 m/s)")
    parser.add_argument("--arm-action-rate-penalty", type=float, default=0.0,
                        help="Extra action-rate penalty magnitude for the 14 arm joints")
    parser.add_argument("--resume-checkpoint", type=Path,
                        help="Resume from a trusted PPO checkpoint under this task's logs")
    parser.add_argument("--num-envs", type=int, default=128)
    parser.add_argument("--steps-per-env", type=int)
    parser.add_argument("--mini-batches", type=int)
    commands = parser.add_mutually_exclusive_group()
    commands.add_argument("--forward-only", action="store_true",
                          help="Train with a constant 0.5 m/s forward command")
    commands.add_argument("--forward-speed-ramp", action="store_true",
                          help="Widen forward command range after 250 and 500 training updates")
    commands.add_argument("--forward-speed-band", action="store_true",
                          help="Sample forward commands from 0.30 to 0.70 m/s")
    commands.add_argument("--bidirectional-speed-band", action="store_true",
                          help="Sample longitudinal commands, including negative lin_vel_x")
    parser.add_argument("--speed-low", type=float, default=0.30,
                        help="Lower bound for --forward-speed-band")
    parser.add_argument("--speed-high", type=float, default=0.70,
                        help="Upper bound for --forward-speed-band")
    parser.add_argument("--endpoint-fraction", type=float, default=0.0,
                        help="Probability mass per endpoint when using --forward-speed-band")
    parser.add_argument("--standing-fraction", type=float, default=0.0,
                        help="Fraction of reset environments forced to a zero-velocity command")
    parser.add_argument("--stand-still-velocity-weight", type=float, default=0.0,
                        help="Additional zero-command penalty on root linear and yaw velocity")
    gait = parser.add_mutually_exclusive_group()
    gait.add_argument("--both-feet-gait", action="store_true",
                        help="Require both foot contacts to match the gait phase to earn gait reward")
    gait.add_argument("--load-transfer-gait", action="store_true",
                      help="Reward load on the scheduled stance foot and penalize both feet airborne")
    parser.add_argument("--swing-clearance", action="store_true",
                        help="Penalize insufficient height of the scheduled swing foot")
    parser.add_argument("--g1-040-stage", choices=("A", "B", "C", "joint"))
    parser.add_argument("--stance-width-weight", type=float, default=0.5)
    parser.add_argument("--yaw-command-observation-scale", type=float, default=1.0)
    parser.add_argument("--learning-rate", type=float)
    parser.add_argument("--entropy-coef", type=float)
    parser.add_argument("--focus-reverse-speed", action="store_true")
    parser.add_argument("--step-support-weight", type=float, default=0.0)
    parser.add_argument("--step-drift-weight", type=float, default=0.0,
                        help="Additional planar drift penalty during zero-twist stepping")
    parser.add_argument("--two-gears", action="store_true")
    parser.add_argument(
        "--sim2real-ready",
        action="store_true",
        help="Enable bounded sensor delay, actuator delay, gain and effort randomization",
    )
    parser.add_argument("--observation-delay-max", type=int, default=1)
    parser.add_argument("--actuator-delay-max", type=int, default=4)
    args = parser.parse_args()
    if not isfinite(args.step_support_weight) or args.step_support_weight < 0:
        parser.error("--step-support-weight must be finite and nonnegative")
    if args.step_support_weight and args.g1_040_stage != "joint":
        parser.error("--step-support-weight requires the joint command sampler")
    if not isfinite(args.step_drift_weight) or args.step_drift_weight < 0:
        parser.error("--step-drift-weight must be finite and nonnegative")
    if args.step_drift_weight and args.g1_040_stage != "joint":
        parser.error("--step-drift-weight requires the joint command sampler")
    if not isfinite(args.fast_yaw_multiplier) or args.fast_yaw_multiplier < 1:
        parser.error("--fast-yaw-multiplier must be finite and at least one")
    if args.fast_yaw_multiplier != 1 and (not args.two_gears or args.yaw_rate_penalty <= 0):
        parser.error("fast yaw weighting requires two gears and a positive yaw-rate penalty")
    if args.two_gears and (args.g1_040_stage != "joint" or args.focus_reverse_speed
                           or (args.speed_low, args.speed_high) != (-1., 1.)):
        parser.error("--two-gears requires joint, speed range [-1, 1] and no reverse-only focus")
    if args.focus_reverse_speed and (args.g1_040_stage != "joint" or args.speed_low > -0.70 or args.speed_high < 0):
        parser.error("reverse speed focus requires joint and the full target band")
    if args.g1_040_stage and not (args.bidirectional_speed_band and args.load_transfer_gait
                                   and args.swing_clearance and args.stand_still_velocity_weight > 0
                                   and not args.endpoint_fraction):
        parser.error("G1-040 requires the bidirectional load-transfer, clearance and stop-velocity baseline")
    if args.learning_rate is not None and (not isfinite(args.learning_rate) or args.learning_rate <= 0):
        parser.error("--learning-rate must be positive")
    if args.entropy_coef is not None and (not isfinite(args.entropy_coef) or args.entropy_coef < 0):
        parser.error("--entropy-coef must be nonnegative")
    if not isfinite(args.yaw_command_observation_scale) or args.yaw_command_observation_scale <= 0:
        parser.error("--yaw-command-observation-scale must be positive")
    if not isfinite(args.stance_width_weight) or args.stance_width_weight < 0:
        parser.error("--stance-width-weight must be finite and nonnegative")
    if not isfinite(args.initial_std) or args.initial_std <= 0:
        parser.error("--initial-std must be finite and positive")
    if args.iterations <= 0:
        parser.error("--iterations must be positive")
    if args.observation_delay_max < 0:
        parser.error("--observation-delay-max must be nonnegative")
    if args.actuator_delay_max < 0:
        parser.error("--actuator-delay-max must be nonnegative")
    if args.linear_tracking_weight is not None and (
        not isfinite(args.linear_tracking_weight) or args.linear_tracking_weight <= 0
    ):
        parser.error("--linear-tracking-weight must be finite and positive")
    if args.angular_tracking_weight is not None and (
        not isfinite(args.angular_tracking_weight) or args.angular_tracking_weight <= 0
    ):
        parser.error("--angular-tracking-weight must be finite and positive")
    if not isfinite(args.yaw_rate_penalty) or args.yaw_rate_penalty < 0:
        parser.error("--yaw-rate-penalty must be finite and nonnegative")
    if not isfinite(args.arm_action_rate_penalty) or args.arm_action_rate_penalty < 0:
        parser.error("--arm-action-rate-penalty must be finite and nonnegative")
    if args.forward_speed_ramp and args.resume_checkpoint is None:
        parser.error("--forward-speed-ramp requires a fixed-forward PPO checkpoint")
    if not 0.0 <= args.endpoint_fraction < 0.5:
        parser.error("--endpoint-fraction must be in [0, 0.5)")
    if not 0.0 <= args.standing_fraction <= 1.0:
        parser.error("--standing-fraction must be in [0, 1]")
    if not isfinite(args.stand_still_velocity_weight) or args.stand_still_velocity_weight < 0:
        parser.error("--stand-still-velocity-weight must be finite and nonnegative")
    if args.endpoint_fraction and not args.forward_speed_band:
        parser.error("--endpoint-fraction requires --forward-speed-band")
    if (
        not isfinite(args.speed_low)
        or not isfinite(args.speed_high)
        or args.speed_low >= args.speed_high
    ):
        parser.error("--speed-low and --speed-high must be finite and low < high")
    if not (args.forward_speed_band or args.bidirectional_speed_band) and (
        args.speed_low, args.speed_high
    ) != (0.30, 0.70):
        parser.error("--speed-low/--speed-high require a speed-band command mode")
    if args.forward_speed_band and args.speed_low < 0.0:
        parser.error("--forward-speed-band requires a nonnegative speed-low")

    cfg = replace(TrainConfig.from_task(TASK), enable_nan_guard=True)
    if args.num_envs < 1:
        parser.error("--num-envs must be positive")
    if args.steps_per_env is not None:
        if args.steps_per_env < 1:
            parser.error("--steps-per-env must be positive")
        cfg.agent.num_steps_per_env = args.steps_per_env
    if args.mini_batches is not None:
        samples = args.num_envs * cfg.agent.num_steps_per_env
        if args.mini_batches < 1 or samples % args.mini_batches:
            parser.error("--mini-batches must be positive and divide the rollout size")
        cfg.agent.algorithm.num_mini_batches = args.mini_batches
    cfg.env.scene.num_envs = args.num_envs
    cfg.agent.seed = args.seed
    cfg.agent.max_iterations = args.iterations
    cfg.agent.logger = "tensorboard"
    cfg.agent.run_name = args.run_name
    if args.sim2real_ready:
        apply_sim2real_profile(
            cfg,
            observation_delay_max=args.observation_delay_max,
            actuator_delay_max=args.actuator_delay_max,
        )
    if args.learning_rate is not None:
        cfg.agent.algorithm.learning_rate = args.learning_rate
    if args.entropy_coef is not None:
        cfg.agent.algorithm.entropy_coef = args.entropy_coef
    distribution = cfg.agent.actor.distribution_cfg
    assert distribution is not None and distribution["class_name"] == "GaussianDistribution"
    distribution["init_std"] = args.initial_std
    if args.linear_tracking_weight is not None:
        cfg.env.rewards["track_linear_velocity"].weight = args.linear_tracking_weight
    if args.angular_tracking_weight is not None:
        cfg.env.rewards["track_angular_velocity"].weight = args.angular_tracking_weight
    if args.yaw_rate_penalty:
        cfg.env.rewards["yaw_rate_error_l2"] = RewardTermCfg(
            func=yaw_rate_error_l2,
            weight=-args.yaw_rate_penalty,
            params={"command_name": "twist", "fast_multiplier": args.fast_yaw_multiplier},
        )
    if args.arm_action_rate_penalty:
        cfg.env.rewards["arm_action_rate_l2"] = RewardTermCfg(
            func=arm_action_rate_l2,
            weight=-args.arm_action_rate_penalty,
            params={"joint_indices": tuple(range(15, 29))},
        )
    if args.stand_still_velocity_weight:
        stand_still = cfg.env.rewards["stand_still"]
        stand_still.func = stand_still_with_velocity
        stand_still.params["velocity_weight"] = args.stand_still_velocity_weight
    start_environment_step = 0
    if args.resume_checkpoint is not None:
        path = args.resume_checkpoint.resolve()
        log_root = (Path("logs/rsl_rl") / cfg.agent.experiment_name).resolve()
        if not path.is_file() or path.parent.parent != log_root:
            parser.error(f"--resume-checkpoint must be a checkpoint inside a run under {log_root}")
        state = torch.load(path, map_location="cpu", weights_only=True)
        if not {"actor_state_dict", "critic_state_dict", "optimizer_state_dict", "iter"} <= state.keys():
            parser.error("--resume-checkpoint requires a full PPO checkpoint")
        learning_rates = {group["lr"] for group in state["optimizer_state_dict"]["param_groups"]}
        if len(learning_rates) != 1:
            parser.error("--resume-checkpoint requires one shared optimizer learning rate")
        # The runner restores Adam but keeps PPO's adaptive learning rate as a separate scalar.
        cfg.agent.algorithm.learning_rate = learning_rates.pop()
        cfg.agent.resume = True
        cfg.agent.load_run = f"^{escape(path.parent.name)}$"
        cfg.agent.load_checkpoint = f"^{escape(path.name)}$"
        if args.forward_speed_ramp:
            infos = state.get("infos") or {}
            start_environment_step = infos.get("env_state", {}).get("common_step_counter")
            if not isinstance(start_environment_step, int) or start_environment_step < 0:
                parser.error("--forward-speed-ramp requires a saved environment step counter")
    if args.both_feet_gait:
        cfg.env.rewards["foot_gait"].func = feet_gait_both_match
    if args.load_transfer_gait:
        cfg.env.rewards["foot_gait"].func = feet_gait_load_transfer
    if args.swing_clearance:
        gait_params = cfg.env.rewards["foot_gait"].params
        clearance = cfg.env.rewards["foot_clearance"]
        clearance.func = feet_swing_clearance
        clearance.params = {
            key: gait_params[key]
            for key in ("period", "offset", "threshold", "command_threshold", "command_name")
        } | {
            "asset_cfg": clearance.params["asset_cfg"],
            "peak_height": 0.04,
            "height_tolerance": 0.04,
        }
    if (
        args.forward_only
        or args.forward_speed_ramp
        or args.forward_speed_band
        or args.bidirectional_speed_band
    ):
        twist = cfg.env.commands["twist"]
        assert isinstance(twist, UniformVelocityCommandCfg)
        vx, vy, yaw = COMMANDS["forward"]
        twist.ranges = twist.Ranges((vx, vx), (vy, vy), (yaw, yaw))
        twist.heading_command = False
        twist.rel_standing_envs = args.standing_fraction
        if args.forward_speed_ramp:
            twist.ranges.lin_vel_x = (0.46, 0.54)
            steps_per_update = cfg.agent.num_steps_per_env
            cfg.env.curriculum["command_vel"].params["velocity_stages"] = [
                {"step": start_environment_step + 250 * steps_per_update, "lin_vel_x": (0.38, 0.62)},
                {"step": start_environment_step + 500 * steps_per_update, "lin_vel_x": (0.30, 0.70)},
            ]
        else:
            cfg.env.curriculum.pop("command_vel", None)
        if args.forward_speed_band or args.bidirectional_speed_band:
            twist.ranges.lin_vel_x = (args.speed_low, args.speed_high)
            if args.endpoint_fraction:
                cfg.env.commands["twist"] = EndpointVelocityCommandCfg(
                    **{field.name: getattr(twist, field.name) for field in fields(twist)},
                    endpoint_fraction=args.endpoint_fraction,
                )
    if args.g1_040_stage:
        cfg.env.rewards["stance_width"] = RewardTermCfg(
            func=StandingWidth, weight=-args.stance_width_weight,
            params={"command_name": "twist", "command_threshold": 0.1, "ramp_s": 0.6},
        )
    if args.g1_040_stage in ("B", "C", "joint"):
        if args.yaw_command_observation_scale != 1.0:
            cfg.agent.save_interval = 50
            for group in ("actor", "critic"):
                cfg.env.observations[group].terms["command"].func = scaled_commands
                cfg.env.observations[group].terms["command"].params["yaw_scale"] = args.yaw_command_observation_scale
        twist = cfg.env.commands["twist"]
        cmd_cfg = InPlaceCommandCfg
        if args.g1_040_stage == "joint":
            cmd_cfg = JointVelocityCommandCfg
            twist.resampling_time_range = (2.0, 4.0)
        cfg.env.commands["twist"] = cmd_cfg(
            **{field.name: getattr(twist, field.name) for field in fields(twist)},
            turns=args.g1_040_stage in ("C", "joint"),
        )
        if args.step_support_weight:
            gait = cfg.env.rewards["foot_gait"].params
            cfg.env.rewards["step_mid_swing_support"] = RewardTermCfg(
                func=step_mid_swing_support, weight=args.step_support_weight,
                params={key: gait[key] for key in ("period", "offset", "threshold", "command_name", "sensor_name")},
            )
        if args.two_gears:
            cfg.env.commands["twist"].two_gears = True
            cfg.env.rewards["fast_speed_tracking"] = RewardTermCfg(
                func=fast_speed_tracking, weight=1.5, params={"command_name": "twist"})
            cfg.agent.save_interval = 500
        if args.focus_reverse_speed:
            cfg.env.commands["twist"].focus_reverse_speed = True
        for group in ("actor", "critic"):
            cfg.env.observations[group].terms["phase"].func = mode_phase
        cfg.env.rewards["pose"].func = ModePosture
        cfg.env.rewards["foot_slip"].func = moving_foot_slip
        cfg.env.rewards["in_place_speed"] = RewardTermCfg(
            func=in_place_speed, weight=-0.10, params={"command_name": "twist"})
        cfg.env.rewards["in_place_drift"] = RewardTermCfg(
            func=in_place_drift, weight=-0.25, params={"command_name": "twist"})
        if args.step_drift_weight:
            cfg.env.rewards["step_drift"] = RewardTermCfg(
                func=in_place_drift, weight=-args.step_drift_weight,
                params={"command_name": "twist", "stepping_only": True})
    launch_training(TASK, cfg)


if __name__ == "__main__":
    main()
