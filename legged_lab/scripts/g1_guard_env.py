# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# All rights reserved.
# Original code is licensed under the BSD-3-Clause license.
#
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The Legged Lab Project Developers.
# All rights reserved.
#
# Copyright (c) 2025-2026, The TienKung-Lab Project Developers.
# All rights reserved.
# Modifications are licensed under the BSD-3-Clause license.
#
# This file contains code derived from the RSL-RL, Isaac Lab, and Legged Lab Projects,
# with additional modifications by the TienKung-Lab Project,
# and is distributed under the BSD-3-Clause license.

"""G1 environment with per-transition timeouts and measured locomotion features."""

import numpy as np
import torch
import isaaclab.sim as sim_utils
from isaaclab.envs.mdp.commands import UniformVelocityCommand, UniformVelocityCommandCfg
from isaaclab.managers import EventManager, RewardManager, SceneEntityCfg
from isaaclab.scene import InteractiveScene
from g1_guard_curriculum import LOAD_TRANSFER_WEIGHTS, STAGE_WEIGHTS
from isaaclab.sim import PhysxCfg, SimulationContext
from isaaclab.utils.buffers import DelayBuffer
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_rotate_inverse, yaw_quat
from legged_lab.envs.tienkung.tienkung_env import TienKungEnv
from legged_lab.utils.env_utils.scene import SceneCfg
from g1_guard_common import LEG_NAMES, ARM_NAMES, ankle_balance_offsets
from g1_guard_commands import MAT_PROFILES, VARIABLE_COMMAND_PROFILES, mid_speed_schedule, sample_v7_commands
from g1_guard_rewards import load_transfer_score, sole_lateral_geometry


class G1VelocityCommand(UniformVelocityCommand):
    def _resample_command(self, env_ids):
        env_ids = torch.as_tensor(env_ids, device=self.device, dtype=torch.long)
        anchor = self.command.new_tensor(self._env.cfg.g1_v7_settings["anchor"])
        if self._env.curriculum_stage < 2:
            self.vel_command_b[env_ids] = anchor
            return
        bounds = self.command.new_tensor(self._env.cfg.g1_v7_settings["ranges"])
        draws = torch.rand((len(env_ids), 3), device=self.device)
        modes = torch.rand(len(env_ids), device=self.device)
        sampled = sample_v7_commands(bounds, draws, modes, getattr(self._env.cfg, "g1_extra_stop_fraction", 0.0))
        use_sample = torch.rand(len(env_ids), device=self.device) < self._env.v7_command_mix
        settings = self._env.cfg.g1_v7_settings
        if "mid_speed_range" in settings:
            command, hold = mid_speed_schedule(env_ids, self.command_counter[env_ids], settings,
                                               sampled, use_sample, self.time_left[env_ids])
            self.vel_command_b[env_ids] = command
            self.time_left[env_ids] = hold
            return
        if self.num_envs >= 4:
            use_sample &= (env_ids // 2) % 4 != 0
        self.vel_command_b[env_ids] = torch.where(use_sample[:, None], sampled, anchor)


class G1GuardEnv(TienKungEnv):
    """Reuse generic stepping/rewards, with an explicit independent G1 joint layout."""
    def __init__(self, cfg, headless):
        self.cfg, self.device = cfg, cfg.device
        self.training_render_interval = 0 if headless else getattr(cfg, "g1_training_render_interval", 0)
        # The parent renders each control step when headless is false. During
        # graphical training we render at the configured interval instead.
        self.headless = headless or self.training_render_interval > 0
        self.physics_dt, self.step_dt = cfg.sim.dt, cfg.sim.dt * cfg.sim.decimation
        self.num_envs = cfg.scene.num_envs
        self.seed(cfg.scene.seed)
        self.sim = SimulationContext(sim_utils.SimulationCfg(
            device=cfg.device, dt=cfg.sim.dt, render_interval=cfg.sim.decimation,
            physx=PhysxCfg(gpu_max_rigid_patch_count=cfg.sim.physx.gpu_max_rigid_patch_count),
            physics_material=sim_utils.RigidBodyMaterialCfg(
                friction_combine_mode="multiply", restitution_combine_mode="multiply",
                static_friction=1.0, dynamic_friction=1.0)))
        scene_cfg = SceneCfg(config=cfg.scene, physics_dt=self.physics_dt, step_dt=self.step_dt)
        # Keep the baseline independent of remote HDR/MDL texture downloads.
        scene_cfg.sky_light.spawn.texture_file = None
        scene_cfg.terrain.visual_material = sim_utils.PreviewSurfaceCfg(diffuse_color=(0.3, 0.35, 0.4))
        self.scene = InteractiveScene(scene_cfg)
        self.sim.reset()
        self.robot = self.scene["robot"]
        self.contact_sensor = self.scene.sensors["contact_sensor"]
        self._terrain_mesh = None
        if getattr(cfg, "g1_terrain_amplitude_m", 0.0):
            self._terrain_mesh = self._load_terrain_mesh()
        command_class = G1VelocityCommand if getattr(cfg, "g1_sample_commands", False) else UniformVelocityCommand
        self.command_generator = command_class(UniformVelocityCommandCfg(
            asset_name="robot", resampling_time_range=cfg.commands.resampling_time_range,
            rel_standing_envs=cfg.commands.rel_standing_envs, rel_heading_envs=cfg.commands.rel_heading_envs,
            heading_command=cfg.commands.heading_command,
            heading_control_stiffness=cfg.commands.heading_control_stiffness,
            debug_vis=cfg.commands.debug_vis, ranges=cfg.commands.ranges), self)
        self.reward_manager = RewardManager(cfg.reward, self)
        self.init_buffers()
        self.event_manager = EventManager(cfg.domain_rand.events, self)
        if "startup" in self.event_manager.available_modes:
            self.event_manager.apply(mode="startup")
        self.reset(torch.arange(self.num_envs, device=self.device))

    def init_buffers(self):
        self.extras = {}

        self.max_episode_length_s = self.cfg.scene.max_episode_length_s
        self.max_episode_length = np.ceil(self.max_episode_length_s / self.step_dt)
        self.num_actions = self.robot.data.default_joint_pos.shape[1]
        self.clip_actions = self.cfg.normalization.clip_actions
        self.clip_obs = self.cfg.normalization.clip_observations

        self.action_scale = self.cfg.robot.action_scale
        self.action_buffer = DelayBuffer(
            self.cfg.domain_rand.action_delay.params["max_delay"], self.num_envs, device=self.device
        )
        self.action_buffer.compute(
            torch.zeros(self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False)
        )
        if self.cfg.domain_rand.action_delay.enable:
            time_lags = torch.randint(
                low=self.cfg.domain_rand.action_delay.params["min_delay"],
                high=self.cfg.domain_rand.action_delay.params["max_delay"] + 1,
                size=(self.num_envs,),
                dtype=torch.int,
                device=self.device,
            )
            self.action_buffer.set_time_lag(time_lags, torch.arange(self.num_envs, device=self.device))
        else:
            self.action_buffer.set_time_lag(
                torch.zeros(self.num_envs, dtype=torch.int, device=self.device),
                torch.arange(self.num_envs, device=self.device))

        self.robot_cfg = SceneEntityCfg(name="robot")
        self.robot_cfg.resolve(self.scene)
        self.termination_contact_cfg = SceneEntityCfg(
            name="contact_sensor", body_names=self.cfg.robot.terminate_contacts_body_names
        )
        self.termination_contact_cfg.resolve(self.scene)
        self.feet_cfg = SceneEntityCfg(name="contact_sensor", body_names=self.cfg.robot.feet_body_names)
        self.feet_cfg.resolve(self.scene)

        if self.num_actions != 29:
            raise ValueError(f"Expected 29 physical joints, got {self.num_actions}")
        self.feet_body_ids, _ = self.robot.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        # Preserve the left/right foot ordering in forces, gait rewards and AMP.
        self.feet_cfg.body_ids, _ = self.contact_sensor.find_bodies(["left_ankle_roll_link", "right_ankle_roll_link"], preserve_order=True)
        self.left_leg_ids, _ = self.robot.find_joints(LEG_NAMES["left"], preserve_order=True)
        self.right_leg_ids, _ = self.robot.find_joints(LEG_NAMES["right"], preserve_order=True)
        self.left_arm_ids, _ = self.robot.find_joints(ARM_NAMES["left"], preserve_order=True)
        self.right_arm_ids, _ = self.robot.find_joints(ARM_NAMES["right"], preserve_order=True)
        self.ankle_joint_ids, _ = self.robot.find_joints([".*_ankle_.*_joint"])
        self.guard_leg_ids = self.left_leg_ids + self.right_leg_ids
        self.fixed_joint_ids = [i for i in range(29) if i not in self.guard_leg_ids]
        if len(set(self.guard_leg_ids)) != 12 or len(self.fixed_joint_ids) != 17:
            raise ValueError("Invalid G1 control mapping")
        self.limit_leg_targets = getattr(self.cfg, "g1_target_limit_margin_rad", 0.0) > 0
        self.ankle_balance = getattr(self.cfg, "g1_ankle_balance", None)
        if self.ankle_balance:
            ordered_legs = LEG_NAMES["left"] + LEG_NAMES["right"]
            self.ankle_pitch_action_ids = [i for i, name in enumerate(ordered_legs) if "ankle_pitch" in name]
            self.ankle_roll_action_ids = [i for i, name in enumerate(ordered_legs) if "ankle_roll" in name]
        if self.limit_leg_targets:
            joint_limits = self.robot.data.joint_pos_limits[:, self.guard_leg_ids]
            center = self.robot.data.default_joint_pos[:, self.guard_leg_ids]
            margin = self.cfg.g1_target_limit_margin_rad
            self.leg_action_min = ((joint_limits[:, :, 0] + margin - center) / self.action_scale).clamp_min(-self.clip_actions)
            self.leg_action_max = ((joint_limits[:, :, 1] - margin - center) / self.action_scale).clamp_max(self.clip_actions)
            if (self.leg_action_min > 0).any() or (self.leg_action_max < 0).any():
                raise ValueError("Default G1 leg pose lies outside the action bounds")
        self.obs_scales = self.cfg.normalization.obs_scales
        self.add_noise = self.cfg.noise.add_noise

        self.episode_length_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.long)
        self.sim_step_counter = 0
        self.time_out_buf = torch.zeros(self.num_envs, device=self.device, dtype=torch.bool)

        self.left_arm_local_vec = torch.tensor([0.0, 0.0, -0.3], device=self.device).repeat((self.num_envs, 1))
        self.right_arm_local_vec = torch.tensor([0.0, 0.0, -0.3], device=self.device).repeat((self.num_envs, 1))

        # Init gait parameter
        self.gait_phase = torch.zeros(self.num_envs, 2, dtype=torch.float, device=self.device, requires_grad=False)
        self.gait_cycle = torch.full(
            (self.num_envs,), self.cfg.gait.gait_cycle, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.phase_ratio = torch.tensor(
            [self.cfg.gait.gait_air_ratio_l, self.cfg.gait.gait_air_ratio_r], dtype=torch.float, device=self.device
        ).repeat(self.num_envs, 1)
        self.phase_offset = torch.tensor(
            [self.cfg.gait.gait_phase_offset_l, self.cfg.gait.gait_phase_offset_r],
            dtype=torch.float,
            device=self.device,
        ).repeat(self.num_envs, 1)
        if getattr(self.cfg, "g1_mirror_start_phase", False):
            self.phase_offset[1::2] = self.phase_offset[1::2].flip(dims=(1,))
        self.action = torch.zeros(
            self.num_envs, self.num_actions, dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_force_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.avg_feet_speed_per_step = torch.zeros(
            self.num_envs, len(self.feet_cfg.body_ids), dtype=torch.float, device=self.device, requires_grad=False
        )
        self.init_obs_buffer()
        self.init_progress_buffers()
        # Buffers retain all 29 joints; the policy controls twelve leg actions.
        self.num_actions = 12

    def compute_current_observations(self):
        actor, critic = super().compute_current_observations()
        if getattr(self.cfg, "g1_phase_inputs_motion_only", False):
            moving = (self.command_generator.command != 0.0).any(dim=1, keepdim=True)
            # The last six actor channels are sin/cos and swing ratios. The
            # critic copies the actor channels before its privileged suffix.
            end = actor.shape[-1]
            actor[:, -6:] *= moving
            critic[:, end - 6:end] *= moving
        return actor, critic

    def init_progress_buffers(self):
        """Finite displacement history, independent of observations and reference phase."""
        self.curriculum_stage = int(getattr(self.cfg, "g1_curriculum_initial_stage", 0))
        profile = getattr(self.cfg, "g1_profile", "v5")
        self.variable_commands = profile in VARIABLE_COMMAND_PROFILES
        self.load_transfer_enabled = profile == "v6" or self.variable_commands
        self.mat_gait = profile in MAT_PROFILES
        self.stable_foot_placement = profile == "v9"
        stages = LOAD_TRANSFER_WEIGHTS if self.load_transfer_enabled else STAGE_WEIGHTS
        self.curriculum_weights = dict(stages[self.curriculum_stage])
        if self.load_transfer_enabled:
            # Each row is [x,y,z,radius] in the corresponding foot link frame.
            geometry = torch.as_tensor(self.cfg.g1_sole_contact_spheres, device=self.device)
            self._sole_points = geometry[..., :3]
            self._sole_radii = geometry[..., 3]
        self.set_curriculum_stage(self.curriculum_stage)
        self.progress_window_steps = max(1, round(getattr(self.cfg, "g1_progress_window_s", 0.5) / self.step_dt))
        self.progress_min_steps = max(1, int(np.ceil(getattr(self.cfg, "g1_progress_min_history_s", 0.25) / self.step_dt)))
        if self.progress_min_steps > self.progress_window_steps:
            raise ValueError("Progress minimum history exceeds the displacement window")
        self._progress_index = 0
        self._progress_count = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
        shape = (self.progress_window_steps + 1, self.num_envs)
        self._root_position_history = torch.zeros((*shape, 2), device=self.device)
        self._root_path_history = torch.zeros(shape, device=self.device)
        self._root_path_length = torch.zeros(self.num_envs, device=self.device)
        self._last_root_position = torch.zeros((self.num_envs, 2), device=self.device)
        if self.variable_commands:
            self.v7_command_mix = 0.20
            self._local_distance = torch.zeros_like(self._last_root_position)
            self._applied_command = torch.zeros((self.num_envs, 3), device=self.device)
            self._previous_command = torch.zeros_like(self._applied_command)
            self._anchor_command = self._applied_command.new_tensor(self.cfg.g1_v7_settings["anchor"])
        self._push_enabled = getattr(self.cfg, "g1_push_force_n", 0.0) > 0.0
        if self._push_enabled:
            self._push_body_ids, _ = self.robot.find_bodies(["pelvis"])
            if len(self._push_body_ids) != 1:
                raise ValueError("Expected a single G1 pelvis body")
            self._push_at = torch.zeros(self.num_envs, dtype=torch.long, device=self.device)
            self._push_until = torch.zeros_like(self._push_at)
            self._push_world = torch.zeros((self.num_envs, 3), device=self.device)
        self._last_foot_xy = torch.zeros((self.num_envs, 2, 2), device=self.device)
        self._swing_start_xy = torch.zeros_like(self._last_foot_xy)
        self._swing_duration = torch.zeros((self.num_envs, 2), device=self.device)
        self._swing_peak_height = torch.zeros_like(self._swing_duration)
        self._stance_duration = torch.zeros_like(self._swing_duration)
        self._foot_was_contact = torch.zeros((self.num_envs, 2), dtype=torch.bool, device=self.device)
        self._swing_started_from_contact = torch.zeros_like(self._foot_was_contact)
        self._swing_was_effective = torch.zeros_like(self._foot_was_contact)
        self._swing_was_bootstrap = torch.zeros_like(self._foot_was_contact)
        self._last_effective_touchdown_leg = torch.full((self.num_envs,), -1, dtype=torch.long, device=self.device)
        self._last_alternating_touchdown_leg = torch.full_like(self._last_effective_touchdown_leg, -1)
        self.reward_features = {}
        self._step_metrics = {}

    def set_curriculum_stage(self, stage):
        """Change the reward stage without fabricating contact or motion history."""
        if isinstance(stage, bool) or int(stage) != stage or not 0 <= int(stage) <= 2:
            raise ValueError(f"G1 curriculum stage must be 0, 1 or 2, got {stage!r}")
        self.curriculum_stage = int(stage)

    def _reset_progress_history(self, env_ids):
        # Root teleports and previous episodes must never enter displacement rewards.
        position = self.robot.data.root_pos_w[env_ids, :2]
        self._root_position_history[:, env_ids] = position.unsqueeze(0)
        if self.variable_commands:
            self._local_distance[env_ids] = 0.0
            self._root_position_history[:, env_ids] = 0.0
        self._root_path_history[:, env_ids] = 0.0
        self._root_path_length[env_ids] = 0.0
        self._last_root_position[env_ids] = position
        self._progress_count[env_ids] = 0
        foot_xy = self.robot.data.body_pos_w[env_ids][:, self.feet_body_ids, :2]
        self._last_foot_xy[env_ids] = foot_xy
        self._swing_start_xy[env_ids] = foot_xy
        self._swing_duration[env_ids] = 0.0
        self._swing_peak_height[env_ids] = 0.0
        self._stance_duration[env_ids] = 0.0
        self._foot_was_contact[env_ids] = False
        self._swing_started_from_contact[env_ids] = False
        self._swing_was_effective[env_ids] = False
        self._swing_was_bootstrap[env_ids] = False
        self._last_effective_touchdown_leg[env_ids] = -1
        self._last_alternating_touchdown_leg[env_ids] = -1

    def _update_reward_features(self):
        """Called after physics, before reward evaluation and before any reset."""
        position = self.robot.data.root_pos_w[:, :2]
        delta_xy = position - self._last_root_position
        self._root_path_length += delta_xy.norm(dim=1)
        self._last_root_position.copy_(position)
        self._progress_index = (self._progress_index + 1) % (self.progress_window_steps + 1)
        if self.variable_commands:
            changed = (self._applied_command != self._previous_command).any(dim=1)
            self._progress_count.masked_fill_(changed, 0)
            self._previous_command.copy_(self._applied_command)
            delta_xyz = torch.nn.functional.pad(delta_xy, (0, 1))
            self._local_distance += quat_rotate_inverse(yaw_quat(self.robot.data.root_quat_w), delta_xyz)[:, :2]
            self._root_position_history[self._progress_index] = self._local_distance
        else:
            self._root_position_history[self._progress_index] = position
        self._root_path_history[self._progress_index] = self._root_path_length
        self._progress_count = (self._progress_count + 1).clamp_max(self.progress_window_steps)
        indices = (self._progress_index - self._progress_count) % (self.progress_window_steps + 1)
        batch = torch.arange(self.num_envs, device=self.device)
        previous_position = self._root_position_history[indices, batch]
        if self.variable_commands:
            displacement = self._local_distance - previous_position
        else:
            displacement_w = position - previous_position
            displacement = quat_rotate_inverse(
                yaw_quat(self.robot.data.root_quat_w), torch.nn.functional.pad(displacement_w, (0, 1)))[:, :2]
        duration = self._progress_count.float() * self.step_dt
        velocity = displacement / duration.clamp_min(self.step_dt).unsqueeze(1)
        path = (self._root_path_length - self._root_path_history[indices, batch]).clamp_min(0.0)
        applied = self._applied_command if self.variable_commands else self.command_generator.command
        command = applied[:, :2]
        command_speed = command.norm(dim=1)
        forward_distance = (displacement * command).sum(dim=1) / command_speed.clamp_min(0.1)
        progress_ratio = (velocity * command).sum(dim=1) / command_speed.square().clamp_min(0.01)
        moving_threshold = 0.029 if self.variable_commands else 0.1
        progress_ratio = torch.where(command_speed > moving_threshold, progress_ratio, 0.0)
        efficiency = (forward_distance / path.clamp_min(1e-6)).clamp(-1.0, 1.0)
        ready = self._progress_count >= self.progress_min_steps
        moving_gate = ((progress_ratio - 0.1) / 0.4).clamp(0.0, 1.0) * efficiency.clamp(0.0, 1.0) * ready

        foot_pos = self.robot.data.body_pos_w[:, self.feet_body_ids]
        sole_z = foot_pos[:, :, 2] - 0.035
        if self.load_transfer_enabled:
            foot_quat = self.robot.data.body_quat_w[:, self.feet_body_ids]
            sphere_count = self._sole_radii.shape[1]
            rotated = quat_apply(
                foot_quat.unsqueeze(2).expand(-1, -1, sphere_count, -1).reshape(-1, 4),
                self._sole_points.unsqueeze(0).expand(self.num_envs, -1, -1, -1).reshape(-1, 3))
            foot_spheres = rotated.reshape(self.num_envs, 2, sphere_count, 3)
            sole_z = foot_pos[:, :, 2] + (foot_spheres[..., 2] - self._sole_radii).amin(dim=2)
        root_ground = self.scene.env_origins[:, 2]
        height = (sole_z - root_ground[:, None]).clamp_min(0.0)
        if getattr(self, "_terrain_mesh", None) is not None:
            centers = foot_pos.unsqueeze(2) + foot_spheres
            probes = torch.cat((centers.flatten(1, 2), self.robot.data.root_pos_w[:, None]), dim=1)
            ground = self._ground_height(probes, root_ground)
            sphere_ground = ground[:, :-1].reshape(self.num_envs, 2, sphere_count)
            height = (centers[..., 2] - self._sole_radii - sphere_ground).amin(dim=2).clamp_min(0.0)
            root_ground = ground[:, -1]
        normal_force = self.contact_sensor.data.net_forces_w[:, self.feet_cfg.body_ids, 2].clamp_min(0.0)
        contact = normal_force > getattr(self.cfg, "g1_foot_contact_threshold_n", 8.0)
        weight = getattr(self.cfg, "g1_robot_mass_kg", 35.115142) * 9.81
        support_slide_speed = self.robot.data.body_lin_vel_w[:, self.feet_body_ids, :2].norm(dim=2)
        support = ((normal_force >= getattr(self.cfg, "g1_support_force_fraction", 0.25) * weight)
                   & (support_slide_speed <= getattr(self.cfg, "g1_max_support_slide_speed_m_s", 0.15)))
        # A brief force flicker is not a new stance-to-swing transition. Require
        # actual preceding support contact and bound airborne credit in time.
        lift_off = (self._foot_was_contact & ~contact
                    & (self._stance_duration >= getattr(self.cfg, "g1_min_stance_time_s", 0.04)))
        self._swing_start_xy = torch.where(lift_off.unsqueeze(2), self._last_foot_xy, self._swing_start_xy)
        self._swing_started_from_contact |= lift_off
        # Duration/peak still contain the completed swing on its touchdown step.
        self._swing_duration = torch.where(contact, self._swing_duration, self._swing_duration + self.step_dt)
        self._swing_peak_height = torch.where(contact, self._swing_peak_height,
                                              torch.maximum(self._swing_peak_height, height))
        step_distance = (foot_pos[:, :, :2] - self._swing_start_xy).norm(dim=2)
        min_lift = getattr(self.cfg, "g1_effective_swing_height_m", 0.025)
        min_air = getattr(self.cfg, "g1_effective_swing_time_s", 0.08)
        bootstrap_lift = self.cfg.g1_bootstrap_swing_height_m if self.load_transfer_enabled else min_lift
        bootstrap_air = self.cfg.g1_bootstrap_swing_time_s if self.load_transfer_enabled else min_air
        max_swing_time = getattr(self.cfg, "g1_max_swing_time_s", 0.55)
        expected_swing = self.gait_phase < self.phase_ratio
        supported_air = (~contact & support.flip(dims=(1,)) & self._swing_started_from_contact
                         & (self._swing_duration <= max_swing_time))
        # Dense shaping starts with the first real millimetres of lift. Phase is
        # used only for this shaping; physically valid landings may be off phase.
        supported_lift = (height / max(bootstrap_lift, 1e-6)).clamp(0.0, 1.0)
        supported_lift = supported_lift * supported_air * expected_swing
        phase_support_score = supported_lift.sum(dim=1) / expected_swing.sum(dim=1).clamp_min(1)
        effective_swing = supported_air & (height >= min_lift)
        self._swing_was_effective |= effective_swing
        self._swing_was_bootstrap |= supported_air & (height >= bootstrap_lift)
        load_score = torch.zeros_like(progress_ratio)
        if self.load_transfer_enabled:
            load_score = load_transfer_score(
                self.gait_phase, self.phase_ratio, normal_force, weight,
                self.cfg.g1_unload_lead_s / self.gait_cycle[:, None],
                self.cfg.g1_unload_end_ramp_s / self.gait_cycle[:, None])
        new_contact = contact & ~self._foot_was_contact
        # A step must have passed through real opposite-leg support. Simultaneous
        # two-foot landings are jumps, and repeated same-side taps are not steps.
        physical_touchdown = (new_contact & support.flip(dims=(1,)) & self._swing_started_from_contact
                              & (new_contact.sum(dim=1, keepdim=True) == 1)
                              & (self._swing_duration <= max_swing_time))
        bootstrap_contact = (physical_touchdown & self._swing_was_bootstrap
                             & (self._swing_duration >= bootstrap_air) & (self._swing_peak_height >= bootstrap_lift))
        legs = torch.arange(2, device=self.device)
        alternating_touchdown = bootstrap_contact & (self._last_alternating_touchdown_leg.unsqueeze(1) != legs)
        self._last_alternating_touchdown_leg = torch.where(
            alternating_touchdown.any(dim=1), alternating_touchdown.long().argmax(dim=1),
            self._last_alternating_touchdown_leg)
        # Keep a separate stricter measure for forward stepping. In-place
        # curriculum events must not satisfy the final forward-step metric.
        effective_touchdown = (physical_touchdown & self._swing_was_effective
                               & (self._swing_duration >= min_air) & (self._swing_peak_height >= min_lift)
                               & (self._last_effective_touchdown_leg.unsqueeze(1) != legs)
                               & (step_distance >= getattr(self.cfg, "g1_effective_step_distance_m", 0.05)))
        self._last_effective_touchdown_leg = torch.where(
            effective_touchdown.any(dim=1), effective_touchdown.long().argmax(dim=1), self._last_effective_touchdown_leg)
        self.reward_features = {
            "root_ground_height": root_ground,
            "window_displacement_xy": displacement,
            "window_velocity_xy": velocity,
            "window_forward_velocity": velocity[:, 0],
            "window_duration_s": duration,
            "window_path_length_m": path,
            "window_ready": ready,
            "progress_ratio": progress_ratio,
            "path_efficiency": efficiency,
            "moving_gate": moving_gate,
            "foot_height_m": height,
            "foot_contact": contact,
            "foot_support": support,
            "foot_normal_force_n": normal_force,
            "expected_swing": expected_swing,
            "supported_lift": supported_lift,
            "phase_support_score": phase_support_score,
            "phase_load_transfer": load_score,
            "alternating_touchdown": alternating_touchdown,
            "bootstrap_touchdown": alternating_touchdown,
            "effective_swing": effective_swing,
            "effective_touchdown": effective_touchdown,
        }
        if self.variable_commands:
            self.reward_features["applied_command"] = applied
            self.reward_features["locomotion_command"] = (applied != 0.0).any(dim=1)
            anchor = (applied == self._anchor_command).all(dim=1)
            self.reward_features["anchor_mask"] = anchor
            self.reward_features["amp_command_mask"] = anchor
            if "mid_speed_range" in self.cfg.g1_v7_settings:
                straight = (applied[:, 0] > 0) & (applied[:, 1:] == 0).all(dim=1)
                self.reward_features["amp_command_mask"] = straight
        if self.mat_gait:
            # The ankle roll link's +X runs from heel to toe. Compare its XY
            # projection to the pelvis heading independently of foot pitch.
            relative = quat_apply(
                quat_conjugate(yaw_quat(self.robot.data.root_quat_w))[:, None, :].expand_as(foot_quat),
                quat_apply(foot_quat, foot_pos.new_tensor([1.0, 0.0, 0.0]).expand_as(foot_pos)))
            self.reward_features["foot_yaw_rad"] = torch.atan2(relative[..., 1], relative[..., 0])
            self.reward_features["completed_swing"] = bootstrap_contact
            self.reward_features["completed_swing_peak_m"] = self._swing_peak_height
        if self.stable_foot_placement:
            lateral_axis = quat_apply(yaw_quat(self.robot.data.root_quat_w),
                                     foot_pos.new_tensor([0.0, 1.0, 0.0]).expand(self.num_envs, -1))
            centers_xy = foot_pos[:, :, None, :2] + foot_spheres[..., :2] - position[:, None, None, :]
            width, gap = sole_lateral_geometry(centers_xy, self._sole_radii, lateral_axis[:, :2])
            self.reward_features["sole_width_m"] = width
            self.reward_features["sole_inner_gap_m"] = gap
        self._swing_duration = torch.where(contact, 0.0, self._swing_duration)
        self._swing_peak_height = torch.where(contact, 0.0, self._swing_peak_height)
        self._swing_started_from_contact &= ~contact
        self._swing_was_effective &= ~contact
        self._swing_was_bootstrap &= ~contact
        self._stance_duration = torch.where(contact, self._stance_duration + self.step_dt, 0.0)
        self._foot_was_contact.copy_(contact)
        self._last_foot_xy.copy_(foot_pos[:, :, :2])

    @staticmethod
    def termination_masks(contact_failure, time_limit):
        """A real failure takes precedence when it coincides with the time limit."""
        return contact_failure | time_limit, time_limit & ~contact_failure

    def check_reset(self):
        # Preserve the parent's bad-contact condition, while distinguishing a
        # terminal failure from a pure time-limit truncation on the same step.
        forces = self.contact_sensor.data.net_forces_w_history[:, :, self.termination_contact_cfg.body_ids]
        contact_failure = (forces.norm(dim=-1).amax(dim=1) > 1.0).any(dim=1)
        episode_limit = self.max_episode_length
        if (self.variable_commands and "mid_speed_range" in self.cfg.g1_v7_settings
                and self.cfg.g1_sample_commands and self.curriculum_stage < 2):
            episode_limit = round(20.0 / self.step_dt)
        dones, timeouts = self.termination_masks(contact_failure, self.episode_length_buf >= episode_limit)
        self._update_reward_features()
        # These reductions own their storage and capture the terminal physics state,
        # rather than the newly reset state returned later by the generic step.
        error = self.robot.data.joint_pos[:, self.fixed_joint_ids] - self.robot.data.default_joint_pos[:, self.fixed_joint_ids]
        self._step_metrics = {
            "G1/fixed_joint_error_rad": error.abs().mean(),
            "G1/forward_velocity": self.robot.data.root_lin_vel_b[:, 0].mean(),
            "G1/yaw_forward_velocity": quat_rotate_inverse(
                yaw_quat(self.robot.data.root_quat_w), self.robot.data.root_lin_vel_w)[:, 0].mean(),
            "G1/window_forward_velocity": self.reward_features["window_forward_velocity"].mean(),
            "G1/window_progress_ratio": self.reward_features["progress_ratio"].mean(),
            "G1/window_path_efficiency": self.reward_features["path_efficiency"].mean(),
            "G1/effective_swing_fraction": self.reward_features["effective_swing"].float().mean(),
            "G1/effective_touchdown_fraction": self.reward_features["effective_touchdown"].float().mean(),
            "G1/phase_support_score": self.reward_features["phase_support_score"].mean(),
            "G1/phase_load_transfer": self.reward_features["phase_load_transfer"].mean(),
            "G1/double_support_fraction": self.reward_features["foot_contact"].all(dim=1).float().mean(),
            "G1/alternating_touchdown_rate": self.reward_features["alternating_touchdown"].float().sum(dim=1).mean() / self.step_dt,
            "G1/effective_touchdown_rate": self.reward_features["effective_touchdown"].float().sum(dim=1).mean() / self.step_dt,
            "G1/upright_fraction": ((-self.robot.data.projected_gravity_b[:, 2] > 0.90)
                                    & ((self.robot.data.root_pos_w[:, 2] - self.reward_features["root_ground_height"]) > 0.65)).float().mean(),
            "G1/curriculum_stage": float(self.curriculum_stage),
            "G1/leg_joint_speed_rms": self.robot.data.joint_vel[:, self.guard_leg_ids].square().mean().sqrt(),
            "G1/current_timeout_fraction": timeouts.float().mean(),
            "G1/current_fall_fraction": (dones & ~timeouts).float().mean(),
        }
        if self.variable_commands:
            f = self.reward_features
            anchor = f["anchor_mask"]
            count = anchor.sum().clamp_min(1)
            error_xy = f["window_velocity_xy"] - f["applied_command"][:, :2]
            if "mid_speed_range" in self.cfg.g1_v7_settings:
                lo, hi = self.cfg.g1_v7_settings["mid_speed_range"]
                vx = f["applied_command"][:, 0]
                medium = f["amp_command_mask"] & (vx >= lo) & (vx <= hi)
                samples = medium.sum().clamp_min(1)
                self._step_metrics.update({
                    "G1/mid_speed_time_fraction": medium.float().mean(),
                    "G1/mid_speed_vx_mae": (error_xy[:, 0].abs() * medium).sum() / samples,
                    "G1/mid_speed_falls_per_env_second": (contact_failure & medium).sum() / (samples * self.step_dt),
                    "G1/anchor_time_fraction": anchor.float().mean(),
                    "G1/straight_amp_eligible_fraction": f["amp_command_mask"].float().mean(),
                })
            self._step_metrics.update({
                "G1/anchor_forward_velocity": (f["window_forward_velocity"] * anchor).sum() / count,
                "G1/anchor_step_rate": (f["effective_touchdown"].sum(dim=1) * anchor).sum() / (count * self.step_dt),
                "G1/command_x": f["applied_command"][:, 0].mean(),
                "G1/command_y_abs": f["applied_command"][:, 1].abs().mean(),
                "G1/command_yaw_abs": f["applied_command"][:, 2].abs().mean(),
                "G1/command_stand_fraction": (~f["locomotion_command"]).float().mean(),
                "G1/tracking_xy_error": error_xy.norm(dim=1).mean(),
                "G1/tracking_yaw_error": (self.robot.data.root_ang_vel_w[:, 2] - f["applied_command"][:, 2]).abs().mean(),
            })
        if self.mat_gait:
            f = self.reward_features
            command = f["applied_command"]
            straight = (command[:, 0] >= 0.10) & (command[:, 1:] == 0.0).all(dim=1)
            support = f["foot_support"] & straight[:, None]
            yaw_deg = torch.rad2deg(f["foot_yaw_rad"])
            completed = f["completed_swing"] & straight[:, None]
            if support.any():
                self._step_metrics["G1/straight_stance_foot_yaw_abs_deg"] = (
                    (yaw_deg.abs() * support).sum() / support.sum())
            if completed.any():
                self._step_metrics["G1/straight_swing_peak_cm"] = (
                    (f["completed_swing_peak_m"] * completed).sum() / completed.sum() * 100)
        if self.stable_foot_placement:
            f = self.reward_features
            straight = (f["applied_command"][:, 1:] == 0.0).all(dim=1)
            width = f["sole_width_m"]
            self._step_metrics["G1/straight_narrow_width_fraction"] = (
                (straight & (width < 0.18)).sum() / straight.sum().clamp_min(1))
            landed = f["completed_swing"].any(dim=1) & straight & f["locomotion_command"]
            if landed.any():
                self._step_metrics["G1/straight_touchdown_width_cm"] = width[landed].mean() * 100
            stood = ~f["locomotion_command"] & (f["window_duration_s"] >= 0.40)
            if stood.any():
                self._step_metrics["G1/settled_stop_speed_m_s"] = (
                    self.robot.data.root_lin_vel_w[:, :2].norm(dim=1)[stood].mean())
                self._step_metrics["G1/settled_stop_double_support"] = f["foot_contact"][stood].all(dim=1).float().mean()
        return dones, timeouts

    def step(self, actions):
        if actions.shape != (self.num_envs, 12):
            raise ValueError(f"Expected ({self.num_envs}, 12), got {actions.shape}")
        if self.variable_commands:
            self._applied_command.copy_(self.command_generator.command)
        if self._push_enabled and self.curriculum_stage >= 2:
            self._apply_pushes()
        full = torch.zeros_like(self.action)
        requested = actions
        if self.ankle_balance:
            pitch, roll = ankle_balance_offsets(
                self.robot.data.projected_gravity_b, self.robot.data.root_ang_vel_b, self.ankle_balance)
            requested = actions.clone()
            requested[:, self.ankle_pitch_action_ids] += pitch[:, None] / self.action_scale
            requested[:, self.ankle_roll_action_ids] += roll[:, None] / self.action_scale
        bounded_actions = requested.clamp(-self.clip_actions, self.clip_actions)
        if self.limit_leg_targets:
            bounded_actions = bounded_actions.clamp(min=self.leg_action_min, max=self.leg_action_max)
        full[:, self.guard_leg_ids] = bounded_actions
        previous = self.action.clone()
        alpha = self.cfg.g1_action_filter_alpha
        if alpha < 1.0:
            full = alpha * full + (1.0 - alpha) * previous
        # The parent only creates a new log when some environment resets. Give
        # every transition its own dictionary so old episode summaries cannot
        # be repeated and stored rollout logs cannot alias subsequent steps.
        self.extras = {"log": {}}
        obs, rewards, dones, infos = super().step(full)
        if (self.training_render_interval
                and self.sim_step_counter // self.cfg.sim.decimation % self.training_render_interval == 0):
            x, y, z = self.robot.data.root_pos_w[0].tolist()
            self.sim.set_camera_view((x + 2.6, y - 2.5, z + 1.1), (x, y, z - 0.15))
            self.sim.render()
        infos["time_outs"] = (self.time_out_buf & dones.bool()).detach().clone()
        infos.setdefault("log", {}).update(self._step_metrics)
        infos["log"]["G1/target_delta_rms_rad"] = self.action_scale * (full[:, self.guard_leg_ids] - previous[:, self.guard_leg_ids]).square().mean().sqrt()
        if self.limit_leg_targets:
            infos["log"]["G1/target_limit_fraction"] = (bounded_actions != requested).float().mean()
        infos["log"] = {key: value.detach().clone() if isinstance(value, torch.Tensor) else value
                        for key, value in infos["log"].items()}
        return obs, rewards, dones, infos

    def reset(self, env_ids):
        if not hasattr(self, "terminal_amp_states"):
            self.terminal_amp_states = torch.zeros((self.num_envs, 52), device=self.device)
        if len(env_ids):
            self.terminal_amp_states[env_ids] = self.get_amp_obs_for_expert_trans()[env_ids]
        super().reset(env_ids)
        self.gait_phase[env_ids] = self.phase_offset[env_ids] % 1.0
        self.action[env_ids] = 0.0
        self._reset_progress_history(env_ids)
        if self._push_enabled:
            self._push_at[env_ids] = self._draw_push_interval(len(env_ids))
            self._push_until[env_ids] = 0

    def _draw_push_interval(self, count):
        lo, hi = self.cfg.g1_v7_settings["push_interval_s"]
        return torch.randint(round(lo / self.step_dt), round(hi / self.step_dt) + 1, (count,), device=self.device)

    def _apply_pushes(self):
        step = self.episode_length_buf
        due = step >= self._push_at
        angle = torch.rand(self.num_envs, device=self.device) * (2.0 * torch.pi)
        direction = torch.stack((angle.cos(), angle.sin(), torch.zeros_like(angle)), dim=1)
        self._push_world = torch.where(due[:, None], direction * self.cfg.g1_push_force_n, self._push_world)
        duration = round(self.cfg.g1_v7_settings["push_duration_s"] / self.step_dt)
        self._push_until = torch.where(due, step + duration, self._push_until)
        self._push_at = torch.where(due, step + self._draw_push_interval(self.num_envs), self._push_at)
        force_world = self._push_world * (step < self._push_until)[:, None]
        force_body = quat_rotate_inverse(self.robot.data.root_quat_w, force_world).unsqueeze(1)
        self.robot.set_external_force_and_torque(force_body, torch.zeros_like(force_body), body_ids=self._push_body_ids)

    def _load_terrain_mesh(self):
        import omni.usd
        from pxr import Usd, UsdGeom
        from isaaclab.utils.warp import convert_to_warp_mesh

        # Generated terrain vertices are already in world coordinates.
        mesh_path = self.scene.terrain.terrain_prim_paths[0]
        parent = omni.usd.get_context().get_stage().GetPrimAtPath(mesh_path)
        mesh = next(UsdGeom.Mesh(prim) for prim in Usd.PrimRange(parent) if prim.IsA(UsdGeom.Mesh))
        vertices = np.array(mesh.GetPointsAttr().Get(), dtype=np.float32)
        faces = np.array(mesh.GetFaceVertexIndicesAttr().Get(), dtype=np.int32).reshape(-1, 3)
        return convert_to_warp_mesh(vertices, faces, device=self.device)

    def _ground_height(self, points, fallback):
        from isaaclab.utils.warp import raycast_mesh

        starts = points.clone()
        starts[..., 2] += 1.0
        directions = torch.zeros_like(starts)
        directions[..., 2] = -1.0
        hits, _, _, _ = raycast_mesh(starts, directions, self._terrain_mesh, max_dist=3.0)
        return torch.where(hits[..., 2].isfinite(), hits[..., 2], fallback[:, None])

    def get_amp_obs_for_expert_trans(self):
        # Keep the loader's 52-value storage format, zeroing unused arms/hands.
        # Active features: right/left leg q,dq and left/right G1 ankle origins.
        obs = torch.zeros((self.num_envs, 52), device=self.device)
        ids = self.right_leg_ids + self.left_leg_ids
        obs[:, 8:20] = self.robot.data.joint_pos[:, ids]
        obs[:, 28:40] = self.robot.data.joint_vel[:, ids]
        local = quat_apply(
            quat_conjugate(self.robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)),
            self.robot.data.body_pos_w[:, self.feet_body_ids] - self.robot.data.root_pos_w[:, None, :])
        obs[:, 46:52] = local.reshape(self.num_envs, 6)
        return obs
