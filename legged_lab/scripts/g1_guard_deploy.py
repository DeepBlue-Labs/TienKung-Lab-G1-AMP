"""Stateful inference from named joint/sensor data to position targets."""

import torch


class G1DeploymentPolicy(torch.nn.Module):
    """Only computes targets. Sensor reads, motor transport and watchdog live outside."""

    def __init__(self, actor, simulation, settings):
        super().__init__()
        self.actor = actor
        self.dt = simulation.control_dt
        self.cycle = simulation.gait_cycle
        self.phase_inputs_motion_only = getattr(simulation, "phase_inputs_motion_only", False)
        self.alpha = simulation.action_filter_alpha
        self.action_scale = simulation.action_scale
        self.clip_obs = simulation.clip_obs
        scales = simulation.obs_scales
        self.gyro_scale = scales["ang_vel"]
        self.gravity_scale = scales["projected_gravity"]
        self.command_scale = scales["commands"]
        self.pos_scale = scales["joint_pos"]
        self.vel_scale = scales["joint_vel"]
        self.prev_scale = scales["actions"]
        gain = simulation.ankle_balance
        self.kp, self.kd = gain["kp"], gain["kd"]
        self.pitch_cap, self.roll_cap = gain["pitch_cap"], gain["roll_cap"]
        for name, value in (
            ("default_q", simulation.default_q), ("phase_offset", simulation.phase_offset),
            ("phase_ratio", simulation.phase_ratio), ("low", simulation.leg_action_min),
            ("high", simulation.leg_action_max), ("bounds", settings["ranges"]),
            ("deadband", settings["deadband"]),
        ):
            self.register_buffer(name, torch.tensor(value, dtype=torch.float32))
        self.register_buffer("leg", torch.tensor(simulation.leg_indices, dtype=torch.long))
        self.register_buffer("pitch", torch.tensor(simulation.pitch_action_ids, dtype=torch.long))
        self.register_buffer("roll", torch.tensor(simulation.roll_action_ids, dtype=torch.long))
        self.register_buffer("previous_action", torch.zeros(29))
        self.register_buffer("history", torch.zeros(10, 102))
        self.steps = 0

    @torch.jit.export
    def reset(self):
        self.steps = 0
        self.previous_action.zero_()
        self.history.zero_()

    def forward(self, gyro_b: torch.Tensor, gravity_b: torch.Tensor, command: torch.Tensor,
                q: torch.Tensor, dq: torch.Tensor) -> torch.Tensor:
        torch._assert(gyro_b.shape == [3] and gravity_b.shape == [3] and command.shape == [3],
                      "Expected gyro, projected gravity, command as 3-vectors")
        torch._assert(q.shape == [29] and dq.shape == [29], "Expected 29 named joint positions and velocities")
        torch._assert(torch.isfinite(torch.cat((gyro_b, gravity_b, command, q, dq))).all(), "Invalid sensor input")
        command = torch.maximum(torch.minimum(command, self.bounds[:, 1]), self.bounds[:, 0])
        command = torch.where(command.abs() >= self.deadband, command, 0.0)
        phase = (self.steps * self.dt / self.cycle + self.phase_offset) % 1.0
        phase_inputs = torch.cat((torch.sin(2.0 * torch.pi * phase),
                                  torch.cos(2.0 * torch.pi * phase), self.phase_ratio))
        if self.phase_inputs_motion_only:
            phase_inputs = phase_inputs * (command != 0.0).any()
        frame = torch.cat((gyro_b * self.gyro_scale, gravity_b * self.gravity_scale,
                           command * self.command_scale, (q - self.default_q) * self.pos_scale,
                           dq * self.vel_scale, self.previous_action * self.prev_scale,
                           phase_inputs)).clamp(-self.clip_obs, self.clip_obs)
        if self.steps == 0:
            self.history.copy_(frame.expand_as(self.history))
        else:
            self.history[:-1].copy_(self.history[1:].clone())
            self.history[-1].copy_(frame)
        legs = self.actor(self.history.reshape(1, 1020)).reshape(12)
        torch._assert(torch.isfinite(legs).all(), "Invalid actor output")
        pitch = (self.kp * gravity_b[0] + self.kd * gyro_b[1]).clamp(-self.pitch_cap, self.pitch_cap)
        roll = (-self.kp * gravity_b[1] + self.kd * gyro_b[0]).clamp(-self.roll_cap, self.roll_cap)
        legs[self.pitch] += pitch / self.action_scale
        legs[self.roll] += roll / self.action_scale
        target_action = torch.zeros_like(self.previous_action)
        target_action[self.leg] = torch.maximum(torch.minimum(legs, self.high), self.low)
        self.previous_action.copy_(self.alpha * target_action + (1.0 - self.alpha) * self.previous_action)
        self.steps += 1
        return self.default_q + self.action_scale * self.previous_action
