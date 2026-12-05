"""Velocity command sampling for G1 experiments."""

from __future__ import annotations

from dataclasses import dataclass

import torch
from mjlab.tasks.velocity.mdp.velocity_command import UniformVelocityCommand, UniformVelocityCommandCfg


class EndpointVelocityCommand(UniformVelocityCommand):
    cfg: EndpointVelocityCommandCfg

    def _resample_command(self, env_ids: torch.Tensor) -> None:
        super()._resample_command(env_ids)
        low, high = self.cfg.ranges.lin_vel_x
        fraction = self.cfg.endpoint_fraction
        uniform = (self.vel_command_b[env_ids, 0] - low) / (high - low)
        # Remap the existing quantile so sampling consumes the same random draws.
        interior = low + (high - low) * ((uniform - fraction) / (1.0 - 2.0 * fraction))
        sampled = torch.where(uniform <= fraction, low, interior)
        self.vel_command_b[env_ids, 0] = torch.where(uniform >= 1.0 - fraction, high, sampled)


@dataclass(kw_only=True)
class EndpointVelocityCommandCfg(UniformVelocityCommandCfg):
    """Use a probability mass at each endpoint of a forward-speed range."""

    endpoint_fraction: float

    def __post_init__(self):
        super().__post_init__()
        low, high = self.ranges.lin_vel_x
        if high <= low or not 0.0 < self.endpoint_fraction < 0.5:
            raise ValueError("Endpoint sampling requires a nonempty range and fraction in (0, 0.5)")
        if self.init_velocity_prob:
            raise ValueError("Endpoint sampling requires init_velocity_prob=0")

    def build(self, env):
        return EndpointVelocityCommand(self, env)


class InPlaceCommand(UniformVelocityCommand):
    """Sample distinct locomotion intents while keeping the three velocity axes."""
    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.in_place = torch.zeros_like(self.is_standing_env)
        self.phase_start = torch.zeros_like(env.episode_length_buf)
        self.origin_xy = torch.zeros((self.num_envs, 2), device=self.device)

    def _resample_command(self, env_ids):
        was_standing = self.is_standing_env[env_ids].clone()
        super()._resample_command(env_ids)
        stand = self.is_standing_env[env_ids]
        draw = torch.rand(len(env_ids), device=self.device)
        step = ~stand & (draw < 0.25)
        turn = ~stand & (draw >= 0.25) & (draw < 0.50) & self.cfg.turns
        # Very low walking commands follow the baseline's standing threshold.
        stand = stand | (~(step | turn) & (self.vel_command_b[env_ids, 0].abs() <= 0.1))
        self.is_standing_env[env_ids] = stand
        self.vel_command_b[env_ids[stand | step | turn]] = 0
        self.vel_command_b[env_ids[turn], 2] = torch.where(draw[turn] < 0.375, -0.25, 0.25)
        reset_anchor = (self.command_counter[env_ids] == 0) | ~self.in_place[env_ids]
        anchor_ids = env_ids[(step | turn) & reset_anchor]
        # During reset, qpos is current before derived world transforms are refreshed.
        data = self.robot.data
        self.origin_xy[anchor_ids] = data.data.qpos[anchor_ids[:, None], data.indexing.free_joint_q_adr[:2]]
        self.in_place[env_ids] = step | turn
        restart = was_standing | (self.command_counter[env_ids] == 0)
        ids = env_ids[restart]
        self.phase_start[ids] = self._env.common_step_counter


@dataclass(kw_only=True)
class InPlaceCommandCfg(UniformVelocityCommandCfg):
    turns: bool = False

    def build(self, env):
        return InPlaceCommand(self, env)


class JointVelocityCommand(InPlaceCommand):
    """Train curved walking, joystick recentering and braking in the same rollouts."""

    def __init__(self, cfg, env):
        super().__init__(cfg, env)
        self.stop_next = torch.zeros_like(self.is_standing_env)

    def _resample_command(self, env_ids):
        previous = self.vel_command_b[env_ids].clone()
        continuing = self.command_counter[env_ids] > 0
        was_walking = continuing & (previous[:, 0].abs() > 0.1)
        super()._resample_command(env_ids)
        draw = torch.rand(len(env_ids), device=self.device)
        recenter = was_walking & (previous[:, 2] != 0)
        stop = continuing & self.stop_next[env_ids]
        brake = was_walking & ~recenter & ~stop & (previous[:, 0].abs() > 0.3) & (draw < 0.25)

        gear_change = torch.zeros_like(stop)
        if self.cfg.two_gears:
            # Keep the current travel direction and turn rate while changing speed.
            gear_change = was_walking & ~stop & ~brake & (draw > 0.75)
            recenter &= ~gear_change

        # Override the new independent draw for these linked command segments.
        linked = recenter | brake | stop | gear_change
        self.in_place[env_ids[linked]] = False
        self.is_standing_env[env_ids[linked]] = stop[linked]
        self.vel_command_b[env_ids[linked]] = 0
        self.vel_command_b[env_ids[recenter], 0] = previous[recenter, 0]
        self.vel_command_b[env_ids[brake], 0] = previous[brake, 0] * 0.5
        self.stop_next[env_ids] = brake

        walking = ~linked & (self.vel_command_b[env_ids, 0].abs() > 0.1)
        if self.cfg.two_gears:
            vx = self.vel_command_b[env_ids, 0]
            gear = torch.rand(len(env_ids), device=self.device)
            fresh = torch.where(gear < 0.25, 0.30, torch.where(gear < 0.60, 1.0, vx.abs()))
            self.vel_command_b[env_ids[walking], 0] = (vx.sign() * fresh)[walking]
            old_vx = previous[gear_change, 0]
            self.vel_command_b[env_ids[gear_change], 0] = old_vx.sign() * torch.where(old_vx.abs() < 0.65, 1.0, 0.30)
            self.vel_command_b[env_ids[gear_change], 2] = previous[gear_change, 2]
        if self.cfg.focus_reverse_speed:
            # On fresh backward draws, map half the uniform quantiles into the target band.
            # Reuse the velocity quantile to keep the random draw count unchanged.
            vx = self.vel_command_b[env_ids, 0]
            low, _ = self.cfg.ranges.lin_vel_x
            q = ((vx - low) / (-0.1 - low)).clamp(0, 1)
            sampled = torch.where(q < 0.5, -0.70 + 0.50 * q,
                                  low + (-0.1 - low) * (2 * q - 1))
            reverse = walking & (vx < -0.1)
            self.vel_command_b[env_ids[reverse], 0] = sampled[reverse]
        yaw_draw = torch.rand(len(env_ids), device=self.device)
        self.vel_command_b[env_ids[walking & (yaw_draw < 0.2)], 2] = -0.25
        self.vel_command_b[env_ids[walking & (yaw_draw >= 0.8)], 2] = 0.25


@dataclass(kw_only=True)
class JointVelocityCommandCfg(InPlaceCommandCfg):
    focus_reverse_speed: bool = False
    two_gears: bool = False

    def build(self, env):
        return JointVelocityCommand(self, env)
