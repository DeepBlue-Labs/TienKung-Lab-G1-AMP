"""Independent G1 baseline. Import only after Isaac Sim has started."""

import copy
import hashlib
import json
import xml.etree.ElementTree as ET
from pathlib import Path

import torch
import isaaclab.sim as sim_utils
from isaaclab.actuators import ImplicitActuatorCfg
from isaaclab.assets import ArticulationCfg
from isaaclab.managers import RewardTermCfg
from isaaclab.terrains import HfWaveTerrainCfg, MeshPlaneTerrainCfg, TerrainGeneratorCfg
from isaaclab.utils.math import quat_apply, quat_conjugate, quat_rotate_inverse, yaw_quat
import legged_lab.mdp as mdp

from legged_lab.envs.tienkung.walk_cfg import TienKungWalkFlatEnvCfg, TienKungWalkAgentCfg
from g1_guard_common import DEFAULT_Q, GUARD_POSE
from g1_guard_commands import (ANCHOR, COMMAND_KEYS, MAT_PROFILES, VARIABLE_COMMAND_PROFILES,
                               fixed_v7_command, make_v7_settings)
from g1_guard_curriculum import LOAD_TRANSFER_REVISION, REVISION, make_curriculum_config
from g1_guard_rewards import (window_velocity_tracking, yaw_rate_error, stand_still,
    foot_heading_error, excess_swing_height, lateral_foot_placement, settled_stop_motion,
    effective_single_support, effective_step_reward, phase_unloading, stationary_with_walk_command)

ROOT = Path(__file__).resolve().parents[2]
ASSETS = ROOT / "legged_lab/assets/g1_29dof"
FEET = ["left_ankle_roll_link", "right_ankle_roll_link"]
BAD_CONTACTS = [".*_knee_link", ".*_shoulder_roll_link", ".*_elbow_link", "pelvis", "torso_link"]
V9_REWARD_VARIANTS = {
    "off": ("mat_foot_placement_2_no_foot_rewards", 0.0),
    "softened": ("mat_foot_placement_2_soft_foot_rewards", 0.85),
    "steady_torso": ("mat_tienkung_torso_1", 0.85),
    "mid_speed": ("mat_tienkung_torso_midspeed_1", 0.85),
}


def feet_spacing(env):
    local = quat_apply(
        quat_conjugate(env.robot.data.root_quat_w[:, None, :].expand(-1, 2, -1)),
        env.robot.data.body_pos_w[:, env.feet_body_ids] - env.robot.data.root_pos_w[:, None, :],
    )
    return (local[:, 0, 1] - local[:, 1, 1] - 0.23).abs()


def upright_motion_gate(env):
    upright = ((-env.robot.data.projected_gravity_b[:, 2] - 0.85) / 0.15).clamp(0.0, 1.0)
    height = env.robot.data.root_pos_w[:, 2] - env.scene.env_origins[:, 2]
    return upright * ((height - 0.55) / 0.15).clamp(0.0, 1.0)


def upright_alive(env):
    return upright_motion_gate(env)


def base_height_error(env):
    ground = env.reward_features.get("root_ground_height", env.scene.env_origins[:, 2])
    height = env.robot.data.root_pos_w[:, 2] - ground
    return (height - env.cfg.g1_reference_base_height).square()


def leg_velocity_l2(env):
    return env.robot.data.joint_vel[:, env.guard_leg_ids].square().sum(dim=1)


def torso_roll_pitch_rate_l2(env, asset_cfg):
    asset = env.scene[asset_cfg.name]
    # World-horizontal angular velocity captures roll/pitch without penalizing
    # an intentional turn about the vertical axis.
    return asset.data.body_ang_vel_w[:, asset_cfg.body_ids[0], :2].square().sum(dim=1)


def torso_lateral_velocity_l2(env, asset_cfg, tolerance):
    asset = env.scene[asset_cfg.name]
    heading = yaw_quat(asset.data.root_quat_w)
    torso_velocity = quat_rotate_inverse(heading, asset.data.body_lin_vel_w[:, asset_cfg.body_ids[0]])
    lateral_error = torso_velocity[:, 1] - env.reward_features["applied_command"][:, 1]
    # Allow the weight transfer needed for a step, including when sidestepping.
    return (lateral_error.abs() - tolerance).clamp_min(0.0).square()


def configure_steady_torso_rewards(reward):
    torso = reward.body_orientation_l2.params["asset_cfg"]
    torso.body_names = "torso_link"
    reward.body_orientation_l2.weight = -4.0
    reward.torso_roll_pitch_rate_l2 = RewardTermCfg(
        func=torso_roll_pitch_rate_l2, weight=-0.30, params={"asset_cfg": copy.deepcopy(torso)})
    reward.torso_lateral_velocity_l2 = RewardTermCfg(
        func=torso_lateral_velocity_l2, weight=-2.0,
        params={"asset_cfg": copy.deepcopy(torso), "tolerance": 0.08})
    reward.lin_vel_z_l2.weight = -1.0
    reward.feet_slide.weight = -0.25
    reward.feet_force.weight = -0.003


def enforce_no_perturbations(cfg):
    """Lock environment perturbations off; PPO action sampling is retained."""
    cfg.g1_no_perturbations = True
    cfg.noise.add_noise = False
    for name in ("lin_vel", "ang_vel", "projected_gravity", "joint_pos", "joint_vel", "height_scan"):
        if hasattr(cfg.noise.noise_scales, name):
            setattr(cfg.noise.noise_scales, name, 0.0)
    cfg.scene.terrain_type, cfg.scene.terrain_generator = "plane", None
    cfg.domain_rand.action_delay.enable = False
    cfg.domain_rand.action_delay.params["min_delay"] = 0
    # Keep the history capacity: action-rate reward reads the previous action.
    events = cfg.domain_rand.events
    events.push_robot = events.add_base_mass = None
    events.physics_material.params.update(static_friction_range=(0.8, 0.8),
                                          dynamic_friction_range=(0.6, 0.6),
                                          restitution_range=(0.0, 0.0), num_buckets=1)
    axes = ("x", "y", "z", "roll", "pitch", "yaw")
    events.reset_base.params.update(pose_range={k: (0.0, 0.0) for k in axes},
                                    velocity_range={k: (0.0, 0.0) for k in axes})
    events.reset_robot_joints.params.update(position_range=(1.0, 1.0), velocity_range=(0.0, 0.0))
    cfg.commands.rel_standing_envs = cfg.commands.rel_heading_envs = 0.0
    cfg.commands.heading_command = False
    cfg.commands.resampling_time_range = (10.0, 10.0)
    cfg.commands.ranges.lin_vel_y = cfg.commands.ranges.ang_vel_z = cfg.commands.ranges.heading = (0.0, 0.0)
    no_perturbation_audit(cfg)


def no_perturbation_audit(cfg):
    """Fail startup if an active perturbation slips into this explicit mode."""
    events = cfg.domain_rand.events
    allowed = {"physics_material", "reset_base", "reset_robot_joints"}
    for name, term in vars(events).items():
        if term is not None and hasattr(term, "mode") and name not in allowed:
            raise ValueError(f"Unexpected event in no-perturbations mode: {name}")
    fixed = lambda values: len(values) == 2 and values[0] == values[1]
    zero = lambda values: tuple(values) == (0.0, 0.0)
    checks = {
        "observation_noise_off": not cfg.noise.add_noise,
        "external_pushes_off": events.push_robot is None,
        "mass_randomization_off": events.add_base_mass is None,
        "action_delay_off": not cfg.domain_rand.action_delay.enable,
        "flat_terrain": cfg.scene.terrain_type == "plane" and cfg.scene.terrain_generator is None,
        "fixed_material": all(fixed(events.physics_material.params[k]) for k in
                              ("static_friction_range", "dynamic_friction_range", "restitution_range")),
        "fixed_root_pose": all(zero(v) for v in events.reset_base.params["pose_range"].values()),
        "zero_root_velocity": all(zero(v) for v in events.reset_base.params["velocity_range"].values()),
        "fixed_joint_reset": tuple(events.reset_robot_joints.params["position_range"]) == (1.0, 1.0)
                             and zero(events.reset_robot_joints.params["velocity_range"]),
        "fixed_command": all(fixed(getattr(cfg.commands.ranges, k)) for k in
                             ("lin_vel_x", "lin_vel_y", "ang_vel_z"))
                         and not cfg.commands.heading_command
                         and cfg.commands.rel_standing_envs == cfg.commands.rel_heading_envs == 0.0,
    }
    if not all(checks.values()):
        raise ValueError(f"No-perturbations audit failed: {checks}")
    return {"mode": "flat_no_perturbations", "checks": checks,
            "command_m_s_rad_s": [cfg.commands.ranges.lin_vel_x[0], 0.0, 0.0],
            "material": {k: events.physics_material.params[k] for k in
                         ("static_friction_range", "dynamic_friction_range", "restitution_range")},
            "ppo_exploration_sampling": "retained; distinct from environment perturbations"}


def make_configs(args):
    cfg, agent = copy.deepcopy(TienKungWalkFlatEnvCfg()), copy.deepcopy(TienKungWalkAgentCfg())
    profile = getattr(args, "profile", None) or "v7"
    if profile not in ("v5", "v6", *VARIABLE_COMMAND_PROFILES):
        raise ValueError(f"Unsupported G1 profile: {profile}")
    v7 = profile in VARIABLE_COMMAND_PROFILES
    v6 = profile == "v6" or v7
    mat = profile in MAT_PROFILES
    stable_placement = profile == "v9"
    reward_variant = getattr(args, "reward_variant", None)
    if reward_variant is not None and not stable_placement:
        raise ValueError("G1 reward variants require profile v9")
    urdf = ASSETS / "g1_29dof.urdf"
    if not urdf.is_file():
        raise FileNotFoundError(f"Missing official G1 assets: {urdf}")
    urdf_tree = ET.parse(urdf).getroot()
    joints = [j for j in urdf_tree.findall("joint") if j.get("type") != "fixed"]
    if {j.get("name") for j in joints} != set(DEFAULT_Q) or len(joints) != 29:
        raise ValueError("Expected exactly the supported 29 G1 body joints")
    efforts = {j.get("name"): float(j.find("limit").get("effort")) for j in joints}
    velocities = {j.get("name"): float(j.find("limit").get("velocity")) for j in joints}
    kp, kd = {}, {}
    for name in DEFAULT_Q:
        if "knee" in name:
            p, d = 150.0, 4.0
        elif "hip" in name:
            p, d = 100.0, 3.0
        elif "ankle" in name:
            p, d = 40.0, 2.0
        elif "waist" in name:
            p, d = 100.0, 3.0
        elif "wrist" in name:
            p, d = 10.0, 0.5
        else:
            p, d = 50.0, 2.5
        kp[name], kd[name] = p, d
    default_q = dict(DEFAULT_Q)
    default_base_height = 0.78
    if v6:
        # Centered stance calibrated with the ankle attitude loop on G1.
        default_base_height = 0.75717
        for side in ("left", "right"):
            for joint, angle in (("hip_pitch", -0.38), ("knee", 0.66), ("ankle_pitch", -0.28)):
                default_q[f"{side}_{joint}_joint"] = angle
    cfg.scene.robot = ArticulationCfg(
        spawn=sim_utils.UrdfFileCfg(
            asset_path=str(urdf), usd_dir=str(ASSETS / "usd"), usd_file_name="g1_29dof.usd",
            fix_base=False, merge_fixed_joints=True, self_collision=False,
            joint_drive=sim_utils.UrdfConverterCfg.JointDriveCfg(
                gains=sim_utils.UrdfConverterCfg.JointDriveCfg.PDGainsCfg(stiffness=0.0, damping=0.0)),
            activate_contact_sensors=True,
            rigid_props=sim_utils.RigidBodyPropertiesCfg(
                disable_gravity=False, linear_damping=0.0, angular_damping=0.0,
                max_linear_velocity=1000.0, max_angular_velocity=1000.0, max_depenetration_velocity=1.0),
            articulation_props=sim_utils.ArticulationRootPropertiesCfg(
                enabled_self_collisions=False, solver_position_iteration_count=8, solver_velocity_iteration_count=4),
        ),
        init_state=ArticulationCfg.InitialStateCfg(pos=(0.0, 0.0, default_base_height), joint_pos=default_q, joint_vel={".*": 0.0}),
        soft_joint_pos_limit_factor=0.9,
        actuators={"body": ImplicitActuatorCfg(
            joint_names_expr=[".*"], stiffness=kp, damping=kd, armature=0.01,
            effort_limit_sim=efforts, velocity_limit_sim=velocities,
        )},
    )
    cfg.scene.num_envs = args.num_envs or (4096 if args.mode == "train" else 1)
    cfg.scene.seed = args.seed
    cfg.device = args.device
    cfg.scene.terrain_type, cfg.scene.terrain_generator = "plane", None
    cfg.scene.max_episode_length_s = 20.0
    cfg.robot.terminate_contacts_body_names = BAD_CONTACTS
    cfg.robot.feet_body_names = FEET
    cfg.noise.add_noise = False
    cfg.domain_rand.action_delay.enable = False
    cfg.commands.rel_standing_envs = cfg.commands.rel_heading_envs = 0.0
    cfg.commands.heading_command = cfg.commands.debug_vis = False
    cfg.commands.ranges.lin_vel_x = (args.command_x, args.command_x)
    cfg.commands.ranges.lin_vel_y = cfg.commands.ranges.ang_vel_z = (0.0, 0.0)
    events = cfg.domain_rand.events
    events.physics_material.params.update(static_friction_range=(0.8, 0.8),
                                          dynamic_friction_range=(0.6, 0.6), restitution_range=(0.0, 0.0))
    events.add_base_mass = events.push_robot = None
    events.reset_base.params["pose_range"] = {k: (0.0, 0.0) for k in ("x", "y", "yaw")}
    events.reset_base.params["velocity_range"] = {k: (0.0, 0.0) for k in ("x", "y", "z", "roll", "pitch", "yaw")}
    events.reset_robot_joints.params.update(position_range=(1.0, 1.0), velocity_range=(0.0, 0.0))
    reward = cfg.reward
    reward.undesired_contacts.params["sensor_cfg"].body_names = BAD_CONTACTS
    for term in (reward.feet_slide, reward.feet_force, reward.feet_too_near, reward.feet_stumble):
        for value in term.params.values():
            if hasattr(value, "body_names"):
                value.body_names = FEET
                value.preserve_order = True
    reward.feet_force.params.update(threshold=350, max_reward=350)
    reward.feet_too_near.params["threshold"] = 0.15
    reward.joint_deviation_hip.params["asset_cfg"].joint_names = [".*_hip_yaw_joint", ".*_hip_roll_joint"]
    reward.joint_deviation_arms.params["asset_cfg"].joint_names = list(GUARD_POSE)
    reward.joint_deviation_legs.params["asset_cfg"].joint_names = [".*_hip_pitch_joint", ".*_knee_joint", ".*_ankle_.*_joint"]
    reward.feet_y_distance.func = feet_spacing
    cfg.g1_profile = profile
    cfg.g1_reward_revision = ("mat_foot_placement_2" if stable_placement else "mat_low_clearance_1" if mat else "variable_velocity_1" if v7
                              else "load_transfer_1" if v6 else "staged_steps_1")
    cfg.g1_algorithm_revision = "raw_amp_timeout_std_2"
    cfg.g1_curriculum_config = make_curriculum_config(
        ANCHOR[0] if v7 else args.command_x, getattr(args, "amp_mode", None) or "after-walking",
        (0.015 if mat and reward_variant != "mid_speed" else 0.05) if getattr(args, "amp_max_mix", None) is None else args.amp_max_mix,
        revision=LOAD_TRANSFER_REVISION if v6 else REVISION)
    cfg.g1_curriculum_initial_stage = 0
    cfg.g1_action_filter_alpha = 0.35
    cfg.g1_mujoco_integrator = "implicitfast"
    cfg.normalization.clip_actions = 4.0
    cfg.g1_progress_window_s = 0.5
    cfg.g1_progress_min_history_s = 0.25
    cfg.g1_foot_contact_threshold_n = 8.0
    cfg.g1_effective_swing_height_m = 0.025
    cfg.g1_effective_swing_time_s = 0.08
    cfg.g1_min_stance_time_s = 0.04
    cfg.g1_max_swing_time_s = 0.55
    cfg.g1_effective_step_distance_m = 0.05
    cfg.g1_support_force_fraction = 0.25
    cfg.g1_max_support_slide_speed_m_s = 0.15
    cfg.g1_robot_mass_kg = sum(float(m.get("value")) for m in urdf_tree.findall("link/inertial/mass"))
    if v6:
        cfg.g1_target_limit_margin_rad = 0.015
        cfg.g1_ankle_balance = dict(kp=3.5, kd=0.38, pitch_cap=0.25, roll_cap=0.20)
        cfg.g1_mirror_start_phase = True
        cfg.g1_bootstrap_swing_height_m = 0.012
        cfg.g1_bootstrap_swing_time_s = 0.06
        cfg.g1_unload_lead_s = 0.07
        cfg.g1_unload_end_ramp_s = 0.09
        cfg.g1_sole_contact_spheres = []
        for name in FEET:
            collisions = urdf_tree.findall(f"link[@name='{name}']/collision")
            if len(collisions) != 4 or any(c.find("geometry/sphere") is None for c in collisions):
                raise ValueError(f"Unexpected G1 sole geometry for {name}")
            cfg.g1_sole_contact_spheres.append([
                [*map(float, c.find("origin").get("xyz").split()), float(c.find("geometry/sphere").get("radius"))]
                for c in collisions])

    reference = ASSETS / ("walk_g1_mat.txt" if mat else "walk_g1_contact.txt")
    report_file = ASSETS / ("mat_reference_report.json" if mat else "contact_reference_report.json")
    if not reference.is_file() or not report_file.is_file():
        raise FileNotFoundError("Generate the contact reference before running G1")
    report = json.loads(report_file.read_text())
    if not v7 and abs(report["command_speed_m_s"] - args.command_x) > 1e-6:
        raise ValueError("Reference speed must match --command-x")
    cfg.g1_reference_file = str(reference)
    cfg.g1_reference_base_height = report["base_height_m"]
    cfg.g1_reference_sha256 = hashlib.sha256(reference.read_bytes()).hexdigest()
    if cfg.g1_reference_sha256 != report["reference_sha256"]:
        raise ValueError("Reference and report hashes differ")
    cfg.gait.gait_cycle = report["cycle_s"]
    cfg.gait.gait_air_ratio_l = cfg.gait.gait_air_ratio_r = report["air_ratio"]

    # Explicit whitelist: inherited static/gait/q-tracking terms stay disabled.
    for term in vars(reward).values():
        if hasattr(term, "weight"):
            term.weight = 0.0
    reward.track_ang_vel_z_exp.weight = 0.10
    reward.lin_vel_z_l2.weight = -0.5
    reward.ang_vel_xy_l2.weight = -0.1
    reward.flat_orientation_l2.weight = -2.5
    reward.energy.weight = -2.5e-4
    reward.dof_acc_l2.weight = -2.5e-7
    reward.action_rate_l2.weight = -0.010
    reward.undesired_contacts.weight = -1.0
    reward.termination_penalty.weight = -150.0
    reward.feet_slide.weight = -0.1
    reward.feet_force.weight = -0.002
    reward.feet_too_near.weight = -1.0
    reward.feet_stumble.weight = -1.0
    reward.dof_pos_limits.weight = -2.0
    reward.ankle_torque.weight = -2.5e-5
    reward.feet_y_distance.weight = -0.25
    # Actual stage coefficients are supplied by the checkpointed curriculum.
    reward.window_velocity_tracking = RewardTermCfg(func=window_velocity_tracking, weight=1.0)
    if v6:
        reward.phase_unloading = RewardTermCfg(func=phase_unloading, weight=1.0)
        reward.track_ang_vel_z_exp.weight = 0.06
        reward.termination_penalty.weight = -65.0
    reward.effective_single_support = RewardTermCfg(func=effective_single_support, weight=1.0)
    # The function returns event / dt, preserving per-touchdown coefficients.
    reward.effective_step = RewardTermCfg(func=effective_step_reward, weight=1.0)
    reward.stationary_with_walk_command = RewardTermCfg(func=stationary_with_walk_command, weight=-1.0)
    reward.upright_alive = RewardTermCfg(func=upright_alive, weight=0.05 if v6 else 0.10)
    reward.base_height_error = RewardTermCfg(func=base_height_error, weight=-2.0)
    reward.leg_velocity_l2 = RewardTermCfg(func=leg_velocity_l2, weight=-2.5e-4)

    agent.seed, agent.device = args.seed, args.device
    agent.resume = False
    agent.experiment_name, agent.run_name = "g1_guard_walk", args.run_name
    agent.max_iterations, agent.logger = args.max_iterations, "tensorboard"
    agent.algorithm.class_name = "G1AMPPPO"
    agent.algorithm.learning_rate = 3e-4
    agent.algorithm.schedule = "adaptive"
    agent.algorithm.desired_kl = 0.01
    agent.algorithm.entropy_coef = 0.003
    agent.algorithm.gamma = 0.99
    agent.num_steps_per_env = 24
    agent.save_interval = 100
    agent.g1_keep_checkpoints = getattr(args, "keep_checkpoints", 3)
    agent.policy.init_noise_std = 0.5 if v6 else 0.6
    agent.min_normalized_std = [0.20 if v6 else 0.15] * 12
    agent.amp_reward_coef = 3.0 * cfg.sim.dt * cfg.sim.decimation
    # Until sustained forward walking, the runner bypasses the AMP reward.
    agent.amp_task_reward_lerp = 1.0
    agent.amp_motion_files = [str(reference)]
    if args.mode == "smoke":
        agent.amp_num_preload_transitions = 1024
    # Current recipe is explicitly disturbance-free; future robustness needs a
    # separate versioned configuration, not silent flags on this baseline.
    enforce_no_perturbations(cfg)
    if v7:
        configure_v7(cfg, args)
    if mat:
        cfg.reward.foot_heading = RewardTermCfg(func=foot_heading_error, weight=-0.80)
        cfg.reward.excess_swing_height = RewardTermCfg(func=excess_swing_height, weight=-0.85)
        if not args.no_perturbations and cfg.g1_sample_commands:
            events.physics_material.params.update(static_friction_range=(0.85, 1.0),
                                                   dynamic_friction_range=(0.65, 0.80))
            cfg.g1_no_perturbations = False
        elif not args.no_perturbations:
            events.physics_material.params.update(static_friction_range=(0.925, 0.925),
                                                   dynamic_friction_range=(0.725, 0.725))
    if stable_placement:
        cfg.g1_phase_inputs_motion_only = True
        cfg.g1_extra_stop_fraction = 0.10
        cfg.reward.feet_too_near.weight = cfg.reward.feet_y_distance.weight = 0.0
        cfg.reward.lateral_foot_placement = RewardTermCfg(func=lateral_foot_placement, weight=-0.80)
        cfg.reward.settled_stop_motion = RewardTermCfg(func=settled_stop_motion, weight=-0.40)
        cfg.reward.stand_still.weight = 0.40
        cfg.reward.yaw_rate_error.weight = -2.0
        if reward_variant is not None:
            cfg.g1_reward_revision, scale = V9_REWARD_VARIANTS[reward_variant]
            for term in (cfg.reward.lateral_foot_placement, cfg.reward.foot_heading, cfg.reward.excess_swing_height):
                term.weight = round(term.weight * scale, 4)
        if reward_variant in ("steady_torso", "mid_speed"):
            configure_steady_torso_rewards(cfg.reward)
    return cfg, agent


def configure_v7(cfg, args):
    settings = getattr(args, "v7_settings", None) or make_v7_settings()
    cfg.g1_v7_settings = settings
    if "long_episode_s" in settings:
        cfg.scene.max_episode_length_s = settings["long_episode_s"]
    sampling = args.mode in ("train", "smoke")
    cfg.g1_sample_commands = sampling
    if sampling:
        ranges = settings["ranges"]
        cfg.commands.resampling_time_range = tuple(settings["hold_s"])
    else:
        fixed = fixed_v7_command((args.command_x, args.command_y, args.command_yaw), settings)
        ranges = [(value, value) for value in fixed]
    for name, limits in zip(COMMAND_KEYS, ranges):
        setattr(cfg.commands.ranges, name, tuple(limits))
    cfg.commands.ranges.heading = None

    height = (settings["terrain_amplitude_m"] if sampling else (args.terrain_height or 0.0))
    force = (settings["push_force_n"] if sampling else (args.push_force or 0.0))
    if args.no_perturbations:
        height = force = 0.0
    cfg.g1_no_perturbations = height == 0.0 and force == 0.0
    cfg.g1_push_force_n = force
    cfg.g1_terrain_amplitude_m = height
    if height:
        cfg.scene.terrain_type = "generator"
        cfg.scene.terrain_generator = TerrainGeneratorCfg(
            seed=args.seed, curriculum=False, size=(20.0, 20.0), border_width=20.0,
            num_rows=2, num_cols=8, horizontal_scale=0.125, vertical_scale=0.001,
            sub_terrains={
                "flat": MeshPlaneTerrainCfg(proportion=0.5),
                "soft_wave": HfWaveTerrainCfg(proportion=0.5, amplitude_range=(height, height), num_waves=3),
            })
    cfg.reward.yaw_rate_error = RewardTermCfg(func=yaw_rate_error, weight=-1.2)
    cfg.reward.stand_still = RewardTermCfg(func=stand_still, weight=0.25)
