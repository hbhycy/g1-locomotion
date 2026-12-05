"""Experimental reward terms for G1 locomotion."""

import torch
from src.tasks.velocity.mdp.rewards import feet_slip, variable_posture


def movement_mask(env, command_name, threshold):
    term = env.command_manager.get_term(command_name)
    if hasattr(term, "in_place"):
        return ~term.is_standing_env
    command = term.command
    return command[:, :2].norm(dim=1) + command[:, 2].abs() > threshold


def phase_cycles(env, period, command_name):
    term = env.command_manager.get_term(command_name)
    steps = (env.common_step_counter - term.phase_start if hasattr(term, "phase_start")
             else env.episode_length_buf)
    return steps * env.step_dt / period


def mode_phase(env, period, command_name):
    angle = phase_cycles(env, period, command_name) * (2 * torch.pi)
    return torch.stack((angle.sin(), angle.cos()), dim=1) * movement_mask(env, command_name, 0.1)[:, None]


def _foot_phase(env, period, offset, command_name):
    phase = phase_cycles(env, period, command_name).unsqueeze(1)
    return (phase + phase.new_tensor(offset)) % 1.0


def feet_gait_both_match(env, period, offset, threshold, command_threshold, command_name, sensor_name):
    """Give gait credit when both feet match their expected contact states."""
    active = movement_mask(env, command_name, command_threshold)
    contact = env.scene[sensor_name].data.current_contact_time > 0
    expected_contact = _foot_phase(env, period, offset, command_name) < threshold
    return ((contact == expected_contact).all(dim=1) & active).float()


def feet_gait_load_transfer(env, period, offset, threshold, command_threshold, command_name, sensor_name):
    """Shape the walking reward using the load on the scheduled stance foot."""
    active = movement_mask(env, command_name, command_threshold)
    feet = env.scene[sensor_name].data
    contact = feet.current_contact_time > 0
    # The netforce sensor gives world-frame forces and can report either sign
    # depending on which body is primary. Use the vertical magnitude on the plane.
    load = feet.force[..., 2].abs() * contact
    expected_contact = _foot_phase(env, period, offset, command_name) < threshold
    stance_load = (load * expected_contact).sum(dim=1)
    swing_load = (load * ~expected_contact).sum(dim=1)
    # The 20 N offset keeps very small forces from earning near-full credit.
    transfer_score = (stance_load - swing_load) / (stance_load + swing_load + 20.0)
    contact_score = (contact == expected_contact).float().mean(dim=1)
    score = torch.where(expected_contact.sum(dim=1) == 1, transfer_score, contact_score)
    score = torch.where(contact.any(dim=1), score, -1.0)
    return torch.where(active, score, 0.0)


def _stepping_mask(term):
    return term.in_place & ~term.is_standing_env & (term.command == 0).all(dim=1)


def step_mid_swing_support(env, period, offset, threshold, command_name, sensor_name):
    """Reward sustained, correctly sided single support during zero-twist stepping."""
    term = env.command_manager.get_term(command_name)
    phase = _foot_phase(env, period, offset, command_name)
    swing_progress = (phase - threshold) / (1.0 - threshold)
    mid_swing = (swing_progress >= 0.25) & (swing_progress <= 0.75)
    feet = env.scene[sensor_name].data
    min_duration = 2 * env.step_dt - 1e-6
    airborne = feet.current_air_time >= min_duration
    other_foot_planted = feet.current_contact_time.flip(dims=(1,)) >= min_duration
    return (_stepping_mask(term) & (mid_swing & airborne & other_foot_planted).any(dim=1)).float()


def feet_swing_clearance(env, period, offset, threshold, command_threshold, command_name,
                         peak_height, height_tolerance, asset_cfg):
    """Penalize a swing foot falling short of the flat-floor clearance target."""
    active = movement_mask(env, command_name, command_threshold)
    phase = _foot_phase(env, period, offset, command_name)
    progress = ((phase - threshold) / (1.0 - threshold)).clamp(0.0, 1.0)
    target = peak_height * torch.sin(torch.pi * progress).square()
    swing = (phase >= threshold) & active.unsqueeze(1)
    height = env.scene[asset_cfg.name].data.site_pos_w[:, asset_cfg.site_ids, 2]
    term = env.command_manager.get_term(command_name)
    if hasattr(term, "in_place"):
        compact = term.in_place[:, None]
        target = torch.where(compact, 0.03 * torch.sin(torch.pi * progress).square(), target)
    shortfall = (target - height).clamp_min(0.0) / height_tolerance
    cost = -torch.expm1(-shortfall.square())
    if hasattr(term, "in_place"):
        excess = (height - target - 0.01).clamp_min(0.0) / height_tolerance
        cost = cost + compact * (-torch.expm1(-excess.square()))
    return (cost * swing).sum(dim=1)


def yaw_rate_error_l2(env, command_name, fast_multiplier=1.0):
    """Square the difference between commanded and measured body-frame yaw rate."""
    command = env.command_manager.get_command(command_name)
    actual = env.scene["robot"].data.root_link_ang_vel_b[:, 2]
    error = (command[:, 2] - actual).square()
    if fast_multiplier == 1.0:
        return error
    gate = ((command[:, 0].abs() - 0.5) / 0.5).clamp(0.0, 1.0)
    return error * (1.0 + (fast_multiplier - 1.0) * gate)


def stand_still_with_velocity(
    env, command_name, command_threshold, velocity_weight, asset_cfg
):
    """Penalize posture error and residual root motion under a zero command."""
    asset = env.scene[asset_cfg.name]
    diff_angle = asset.data.joint_pos[:, asset_cfg.joint_ids] - asset.data.default_joint_pos[:, asset_cfg.joint_ids]
    posture_error = torch.sum(torch.square(diff_angle), dim=1)
    root_velocity = torch.sum(torch.square(asset.data.root_link_lin_vel_b[:, :2]), dim=1)
    root_velocity += torch.square(asset.data.root_link_ang_vel_b[:, 2])
    active = ~movement_mask(env, command_name, command_threshold)
    return active * (posture_error + velocity_weight * root_velocity)


def arm_action_rate_l2(env, joint_indices):
  """Penalize changes in the 14 arm policy actions separately from the body."""
  action = env.action_manager.action[:, joint_indices]
  previous = env.action_manager.prev_action[:, joint_indices]
  return (action - previous).square().mean(dim=1)


class StandingWidth:
    """Per-environment braking ramp and signed ankle-width cost on flat ground."""
    def __init__(self, cfg, env):
        robot = env.scene["robot"]
        self.ankles = [robot.find_bodies(side + "_ankle_roll_link")[0][0] for side in ("left", "right")]
        self.elapsed = torch.zeros(env.num_envs, device=env.device)

    def reset(self, env_ids):
        self.elapsed[env_ids] = 0

    def __call__(self, env, command_name, command_threshold, ramp_s):
        stand = ~movement_mask(env, command_name, command_threshold)
        self.elapsed = torch.where(stand, self.elapsed + env.step_dt, 0.)
        data = env.scene["robot"].data
        delta = data.body_link_pos_w[:, self.ankles[0]] - data.body_link_pos_w[:, self.ankles[1]]
        yaw = data.heading_w
        width = delta[:, 1] * yaw.cos() - delta[:, 0] * yaw.sin()
        cost = (((width - 0.25).abs() - 0.05).clamp_min(0.) / 0.10).square()
        return cost * (self.elapsed / ramp_s).clamp(max=1.)


def in_place_drift(env, command_name, stepping_only=False):
    term = env.command_manager.get_term(command_name)
    delta = term.robot.data.root_link_pos_w[:, :2] - term.origin_xy
    active = _stepping_mask(term) if stepping_only else term.in_place
    return active * (delta / 0.15).square().sum(dim=1)


def moving_foot_slip(env, command_name, command_threshold, sensor_name, asset_cfg):
    cost = feet_slip(env, sensor_name, command_name, -1.0, asset_cfg)
    return cost * movement_mask(env, command_name, command_threshold)


class ModePosture(variable_posture):
    """Use walking joint tolerances when the zero-speed command means stepping."""

    def __call__(self, env, asset_cfg, command_name, **params):
        ordinary = super().__call__(env, asset_cfg=asset_cfg, command_name=command_name, **params)
        delta = (env.scene[asset_cfg.name].data.joint_pos - self.default_joint_pos)[:, asset_cfg.joint_ids]
        walking = torch.exp(-(delta / self.std_walking).square().mean(dim=1))
        return torch.where(env.command_manager.get_term(command_name).in_place, walking, ordinary)


def in_place_speed(env, command_name):
    term = env.command_manager.get_term(command_name)
    velocity = term.robot.data.root_link_lin_vel_w[:, :2]
    return term.in_place * (velocity / 0.20).square().sum(dim=1)


def scaled_commands(env, command_name, yaw_scale=1.0):
    """Keep the new yaw command in the input range learned by the longitudinal model."""
    command = env.command_manager.get_command(command_name).clone()
    command[:, 2] = command[:, 2] / yaw_scale
    return command


def fast_speed_tracking(env, command_name):
    """Emphasize signed body-forward speed tracking as demand rises above 0.5 m/s."""
    target = env.command_manager.get_command(command_name)[:, 0]
    vx = env.scene["robot"].data.root_link_lin_vel_b[:, 0]
    gate = ((target.abs() - 0.5) / 0.5).clamp(0.0, 1.0)
    return gate * torch.exp(-(vx - target).abs() / 0.35)
