"""G1 staged locomotion objectives, independent of Isaac Sim imports.

All outputs are reward densities; RewardManager applies control dt once.
The environment supplies displacement/contact features once per physics step.
Positive locomotion credit requires balance; negative errors are retained.
Curriculum coefficients are read at evaluation time, so a stage change takes
effect without rebuilding RewardManager or losing its episode accounting.
"""

import torch


def _coefficient(env, name, default=1.0):
    """The configuration uses unit base weights; stage values carry magnitudes.

    Nonnegative cost magnitudes use a negative RewardTermCfg base weight.
    With no curriculum attached, the original single-stage helper units remain
    usable by the independent objective contracts.
    """
    return getattr(env, "curriculum_weights", {}).get(name, default)


def _upright_gate(env):
    upright = ((-env.robot.data.projected_gravity_b[:, 2] - 0.85) / 0.15).clamp(0.0, 1.0)
    ground = env.reward_features.get("root_ground_height", env.scene.env_origins[:, 2])
    height = env.robot.data.root_pos_w[:, 2] - ground
    return upright * ((height - 0.55) / 0.15).clamp(0.0, 1.0)


def _gate_positive(value, gate):
    """Removing balance must not remove an unfavorable signed error."""
    return value.clamp_max(0.0) + value.clamp_min(0.0) * gate


def window_velocity_tracking(env):
    """Strictly concave tracking of finite-window root displacement velocity.

    For a .5m/s command, standing scores zero and exact tracking scores one.
    Squared velocity error makes nonzero variance strictly worse than its
    mean velocity, so zero-mean forward/backward oscillation loses to stance.
    """
    command = env.reward_features.get("applied_command", env.command_generator.command)[:, :2]
    velocity = env.reward_features["window_velocity_xy"]
    scale = command.norm(dim=1).clamp_min(0.25 if "applied_command" in env.reward_features else 0.1)
    score = 1.0 - (velocity - command).square().sum(dim=1) / scale.square()
    gate = _upright_gate(env) * env.reward_features["window_ready"].float()
    return _coefficient(env, "window_velocity_tracking") * _gate_positive(score, gate)


def signed_displacement_progress(env):
    """Signed progress; never rectify each forward half of an oscillation."""
    command = env.command_generator.command[:, :2]
    velocity = env.reward_features["window_velocity_xy"]
    norm2 = command.square().sum(dim=1)
    progress = torch.where(
        norm2 > 0.01,
        (velocity * command).sum(dim=1) / norm2.clamp_min(0.01),
        torch.zeros_like(norm2),
    )
    gate = _upright_gate(env) * env.reward_features["window_ready"].float()
    return _gate_positive(progress, gate)


def load_transfer_score(phase, swing_ratio, normal_force, body_weight, lead_phase, end_ramp_phase):
    """Give credit for moving load toward the scheduled stance foot while both feet can still touch."""
    shifted = (phase + lead_phase) % 1.0
    ramp_in = (shifted / lead_phase).clamp(0.0, 1.0)
    ramp_out = ((swing_ratio + lead_phase - shifted) / end_ramp_phase).clamp(0.0, 1.0)
    swing = torch.minimum(ramp_in, ramp_out)
    swing = swing.square() * (3.0 - 2.0 * swing)
    target_left = 0.5 + 0.46 * (swing[:, 1] - swing[:, 0])
    total = normal_force.sum(dim=1)
    left_share = normal_force[:, 0] / total.clamp_min(1e-6)
    # An equal split scores zero even in swing. A fixed bias is penalized when
    # the schedule expects the other foot to carry weight.
    improvement = 4.0 * ((0.5 - target_left).square() - (left_share - target_left).square())
    loaded = ((total / body_weight - 0.30) / 0.50).clamp(0.0, 1.0)
    return improvement * loaded


def phase_unloading(env):
    value = env.reward_features["phase_load_transfer"]
    if "locomotion_command" in env.reward_features:
        value = value * env.reward_features["locomotion_command"]
    return _coefficient(env, "phase_unloading") * _gate_positive(value, _upright_gate(env))


def effective_single_support(env):
    """Dense cold-start credit during a finite, phase-compatible real swing.

    ``supported_lift`` is an environment-verified height ramp from zero to one
    over the first .025 m: real takeoff, opposite loaded/nonsliding support,
    expected swing phase, and a bounded flight duration are prerequisites.
    This supplies a gradient for small initial lifts without demanding forward
    progress. It pays neither ground-foot unloading nor a perpetually raised
    foot. Phase/contact credit is deliberately not added a second time.
    """
    lift = env.reward_features.get("supported_lift")
    if lift is None:
        # Backwards-compatible pure helper tests; v5 environments supply the
        # validated dense ramp and never enter this fallback.
        lift = env.reward_features["effective_swing"].float()
    score = lift.sum(dim=1)
    if "locomotion_command" in env.reward_features:
        score = score * env.reward_features["locomotion_command"]
    return _coefficient(env, "effective_single_support") * score * _upright_gate(env)


def effective_step_reward(env):
    """Reward alternating landings before requiring translating footsteps.

    Stages 0/1 pay ``alternating_touchdown`` without a root-motion/window gate.
    The environment checks a real prior liftoff, minimum air time/peak height,
    opposite loaded nonsliding support, a single landing, and alternating sides.
    Stage 2 retains a small such event credit and adds progress credit for
    ``effective_touchdown``: the stricter foot-travel event with net root motion
    and path efficiency. Thus final training still has an accessible stepping
    signal before translation is perfect, while velocity tracking decides the
    desired root speed. Coefficients are per event, independent of control dt.
    """
    strict = env.reward_features["effective_touchdown"]
    alternating = env.reward_features.get("alternating_touchdown")
    if alternating is None:
        alternating = torch.zeros_like(strict)
    bootstrap = getattr(env, "curriculum_stage", 2) < 2
    alternating_weight = _coefficient(env, "effective_step", 1.0 if bootstrap else 0.0)
    progress_weight = _coefficient(env, "effective_step_progress", 0.0 if bootstrap else 1.0)
    gate = env.reward_features["moving_gate"] * env.reward_features["window_ready"].float()
    event_credit = (alternating_weight * alternating.float().sum(dim=1)
                    + progress_weight * strict.float().sum(dim=1) * gate)
    if "locomotion_command" in env.reward_features:
        event_credit = event_credit * env.reward_features["locomotion_command"]
    return event_credit * _upright_gate(env) / env.step_dt


def stationary_with_walk_command(env):
    """Small penalty for a moving command without net forward progress."""
    command = env.reward_features.get("applied_command", env.command_generator.command)[:, :2]
    moving = command.norm(dim=1) > (0.029 if "applied_command" in env.reward_features else 0.1)
    progress = env.reward_features["progress_ratio"]
    # It remains a cost when balance is lost; falling cannot switch it off.
    # This hinge cost is convex: backward motion must not saturate at the
    # stance cost while forward motion removes it, which rewards oscillation.
    return (_coefficient(env, "stationary_with_walk_command")
            * moving.float() * (1.0 - progress / 0.2).clamp_min(0.0))


def yaw_rate_error(env):
    target = env.reward_features["applied_command"][:, 2]
    return (env.robot.data.root_ang_vel_w[:, 2] - target).square()


def foot_heading_error(env):
    features = env.reward_features
    command = features["applied_command"]
    # A foot may rotate when lifted for a turn or a side step. Keep the
    # strongest alignment objective during stance and straight walking.
    maneuver = torch.maximum(command[:, 1].abs() / 0.10, command[:, 2].abs() / 0.25)
    maneuver = maneuver.clamp_max(1.0)
    tolerance = (0.07 + 0.14 * maneuver).unsqueeze(1)
    stance_weight = torch.where(features["foot_contact"], 1.0, 0.35)
    excess = (features["foot_yaw_rad"].abs() - tolerance).clamp_min(0.0)
    return (stance_weight * (excess / 0.35).square()).mean(dim=1)


def excess_swing_height(env):
    features = env.reward_features
    # No penalty below 3.5 cm above the ground, including the height required
    # for a valid step. Penalize both feet if neither is in contact.
    excess = (features["foot_height_m"] - 0.035).clamp_min(0.0)
    airborne = ~features["foot_contact"]
    return ((excess / 0.025).square() * airborne).sum(dim=1)


def sole_lateral_geometry(centers_xy, radii, lateral_axis):
    """Return signed center width and inside-edge gap for left/right soles."""
    lateral = (centers_xy * lateral_axis[:, None, None, :]).sum(dim=-1)
    center = lateral.mean(dim=2)
    width = center[:, 0] - center[:, 1]
    left_edge = (lateral[:, 0] - radii[0]).amin(dim=1)
    right_edge = (lateral[:, 1] + radii[1]).amax(dim=1)
    return width, left_edge - right_edge


def lateral_foot_placement(env):
    features = env.reward_features
    command = features["applied_command"]
    maneuver = torch.maximum(command[:, 1].abs() / 0.10, command[:, 2].abs() / 0.25).clamp_max(1.0)
    width = features["sole_width_m"]
    narrow = ((0.20 - 0.06 * maneuver - width) / 0.05).clamp_min(0.0)
    wide = ((width - 0.30 - 0.03 * maneuver) / 0.05).clamp_min(0.0)
    gap = ((0.035 - 0.025 * maneuver - features["sole_inner_gap_m"]) / 0.04).clamp_min(0.0)
    # Shape placement most strongly near the ground without allowing a wide
    # stance or a crossed swing foot to escape the cost.
    near_ground = (1.0 - features["foot_height_m"].amax(dim=1) / 0.055).clamp(0.35, 1.0)
    return near_ground * (narrow.square() + 0.45 * wide.square()) + gap.square()


def settled_stop_motion(env):
    features = env.reward_features
    # A short transition allows the incoming step to finish and catch balance.
    settled = ((features["window_duration_s"] - 0.16) / 0.24).clamp(0.0, 1.0)
    planar = env.robot.data.root_lin_vel_w[:, :2].square().sum(dim=1) / 0.20**2
    swing = ((features["foot_height_m"] - 0.012) / 0.028).clamp_min(0.0)
    return (planar + 0.5 * swing.square().sum(dim=1)) * settled * ~features["locomotion_command"]


def stand_still(env):
    still = ~env.reward_features["locomotion_command"]
    planted = env.reward_features["foot_contact"].all(dim=1)
    speed_sq = env.robot.data.joint_vel[:, env.guard_leg_ids].square().mean(dim=1)
    return still * planted * torch.exp(-speed_sq) * _upright_gate(env)
