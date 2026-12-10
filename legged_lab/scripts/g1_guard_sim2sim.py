"""Export the fixed-arm guard actor and evaluate it in MuJoCo (no Isaac Sim)."""

import argparse
import contextlib
import json
import math
import queue
import re
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn
import yaml
from g1_guard_common import ankle_balance_offsets
from g1_guard_commands import MAT_PROFILES, VARIABLE_COMMAND_PROFILES, fixed_v7_command
from g1_guard_deploy import G1DeploymentPolicy


def load_yaml(path):
    # Saved Isaac Lab YAML contains Python tags; BaseLoader treats them as data.
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def export_actor(checkpoint, agent, output):
    from rsl_rl.utils.utils import Normalizer

    if agent["empirical_normalization"].lower() != "false":
        raise ValueError("This entry supports the G1 fixed-arm unnormalized actor only")
    if agent["policy"]["class_name"] != "ActorCritic":
        raise ValueError("Expected the feed-forward G1 fixed-arm ActorCritic")

    # The reviewed Normalizer has plain NumPy state and no custom pickle hooks.
    # Keep restricted loading enabled; never fall back to weights_only=False.
    allowed = [
        Normalizer, np.ndarray, np.dtype,
        np.core.multiarray._reconstruct, np.core.multiarray.scalar,
        type(np.dtype("float64")), type(np.dtype("float32")),
    ]
    with torch.serialization.safe_globals(allowed):
        saved = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = {
        key.removeprefix("actor."): value
        for key, value in saved["model_state_dict"].items()
        if key.startswith("actor.")
    }
    activations = {
        "elu": nn.ELU, "selu": nn.SELU, "relu": nn.ReLU,
        "crelu": nn.CELU, "lrelu": nn.LeakyReLU,
        "tanh": nn.Tanh, "sigmoid": nn.Sigmoid, "identity": nn.Identity,
    }
    activation = activations[agent["policy"]["activation"]]
    indices = sorted(int(key.split(".")[0]) for key in state if key.endswith(".weight"))
    if indices != [0, 2, 4, 6]:
        raise ValueError(f"Unexpected actor layer layout: {indices}")
    layers = []
    for index in indices:
        weight = state[f"{index}.weight"]
        layers.append(nn.Linear(weight.shape[1], weight.shape[0]))
        if index != indices[-1]:
            layers.append(activation())
    actor = nn.Sequential(*layers).eval()
    actor.load_state_dict(state, strict=True)
    if state["0.weight"].shape[1] != 1020 or state["6.weight"].shape[0] != 12:
        raise ValueError("Expected G1 fixed-arm actor: 1020 observations -> 12 leg actions")
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint actor contains non-finite weights")

    scripted = torch.jit.script(actor)
    probe = torch.randn(4, 1020, generator=torch.Generator().manual_seed(42)) * 0.1
    with torch.inference_mode():
        torch.testing.assert_close(scripted(probe), actor(probe), rtol=1e-6, atol=1e-6)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(scripted, str(output))
    print(f"[INFO] Checkpoint iteration: {saved['iter']}", flush=True)
    print(f"[INFO] Exported 1020 -> 12 actor: {output}", flush=True)
    return scripted


def inverse_rotate(quaternion, vector):
    # MuJoCo free-joint and framequat quaternions use w,x,y,z.
    w, xyz = quaternion[0], quaternion[1:]
    cross = np.cross(xyz, vector)
    return vector - 2.0 * w * cross + 2.0 * np.cross(xyz, cross)


def joint_parameter(actuators, name, parameter):
    matches = []
    for actuator in actuators.values():
        if not any(re.fullmatch(pattern, name) for pattern in actuator["joint_names_expr"]):
            continue
        value = actuator[parameter]
        if isinstance(value, dict):
            matches.extend(float(v) for pattern, v in value.items() if re.fullmatch(pattern, name))
        else:
            matches.append(float(value))
    if len(matches) != 1:
        raise ValueError(f"Expected one {parameter} for {name}, got {matches}")
    return matches[0]


class MujocoKeyboard:
    """Queue viewer-thread key presses and update targets on the simulation thread."""

    INCREMENTS = {
        ord("W"): (0, 0.05), ord("S"): (0, -0.05),
        ord("A"): (1, 0.05), ord("D"): (1, -0.05),
        ord("Q"): (2, 0.10), ord("E"): (2, -0.10),
    }
    STOP = ord("X")

    def __init__(self, command, settings):
        self._requested = list(command)
        self._settings = settings
        self._pending = queue.SimpleQueue()

    def on_key(self, keycode):
        if keycode in self.INCREMENTS or keycode == self.STOP:
            self._pending.put(keycode)

    def update(self, command):
        changed = False
        while True:
            try:
                keycode = self._pending.get_nowait()
            except queue.Empty:
                break
            if keycode == self.STOP:
                self._requested[:] = [0.0, 0.0, 0.0]
            else:
                axis, delta = self.INCREMENTS[keycode]
                lo, hi = self._settings["ranges"][axis]
                self._requested[axis] = min(hi, max(lo, round(self._requested[axis] + delta, 8)))
            changed = True
        if changed:
            values = fixed_v7_command(self._requested, self._settings)
            command[:] = values
            print(f"[KEYBOARD] vx={values[0]:+.2f} m/s  vy={values[1]:+.2f} m/s  "
                  f"yaw={values[2]:+.2f} rad/s", flush=True)


class GuardSimulation:
    def __init__(self, policy, env, layout, model_path, command_x, command_y=0.0, command_yaw=0.0,
                 *, friction=None):
        self.policy = policy
        self.cfg = env
        self.layout = layout
        if layout.get("robot") != "unitree_g1_29dof":
            raise ValueError("This entry accepts only G1 29-DoF checkpoints")
        self.joint_names = layout["physical_joint_names"]
        if len(set(self.joint_names)) != 29:
            raise ValueError("Invalid 29-joint saved layout")
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        integrators = {"Euler": mujoco.mjtIntegrator.mjINT_EULER, "implicitfast": mujoco.mjtIntegrator.mjINT_IMPLICITFAST}
        self.integrator = env.get("g1_mujoco_integrator", "Euler")
        self.model.opt.integrator = integrators[self.integrator]
        self.action_filter_alpha = float(env.get("g1_action_filter_alpha", 1.0))
        if not 0.0 < self.action_filter_alpha <= 1.0:
            raise ValueError("Invalid saved action filter coefficient")
        self.model.opt.timestep = float(env["sim"]["dt"])
        self.decimation = int(env["sim"]["decimation"])
        self.control_dt = self.model.opt.timestep * self.decimation
        self.history_length = int(env["robot"]["actor_obs_history_length"])
        if self.history_length != 10 or self.model.nu != 29:
            raise ValueError("Expected 10 history frames and 29 articulated actuators")
        self.action_scale = float(env["robot"]["action_scale"])
        self.obs_scales = {key: float(value) for key, value in env["normalization"]["obs_scales"].items()}
        self.clip_obs = float(env["normalization"]["clip_observations"])
        self.clip_actions = float(env["normalization"]["clip_actions"])
        self.command = np.array([command_x, command_y, command_yaw], dtype=np.float32)
        self.controller = None
        self.phase_inputs_motion_only = str(env.get("g1_phase_inputs_motion_only", False)).lower() == "true"
        balance_cfg = env.get("g1_ankle_balance")
        self.ankle_balance = {key: float(value) for key, value in balance_cfg.items()} if balance_cfg else None
        self.gait_cycle = float(env["gait"]["gait_cycle"])
        self.phase_offset = np.array([
            float(env["gait"]["gait_phase_offset_l"]),
            float(env["gait"]["gait_phase_offset_r"]),
        ])
        self.phase_ratio = np.array([
            float(env["gait"]["gait_air_ratio_l"]),
            float(env["gait"]["gait_air_ratio_r"]),
        ], dtype=np.float32)
        self.leg_indices = [self.joint_names.index(name) for name in layout["leg_action_joint_names"]]
        if self.ankle_balance:
            self.pitch_action_ids = [i for i, name in enumerate(layout["leg_action_joint_names"]) if "ankle_pitch" in name]
            self.roll_action_ids = [i for i, name in enumerate(layout["leg_action_joint_names"]) if "ankle_roll" in name]
        self.arm_indices = [self.joint_names.index(name) for name in layout["guard_arm_pose_rad"]]
        if len(set(self.leg_indices)) != 12 or len(set(self.arm_indices)) != 14:
            raise ValueError("Invalid saved control_layout.json")

        init = env["scene"]["robot"]["init_state"]
        defaults = {name: float(value) for name, value in init["joint_pos"].items()}
        for name, value in layout["guard_arm_pose_rad"].items():
            if not math.isclose(defaults[name], float(value), abs_tol=1e-6):
                raise ValueError(f"Saved arm pose and env.yaml differ for {name}")
        self.default_q = np.array([defaults[name] for name in self.joint_names])
        self.joint_ids = np.array([self.model.joint(name).id for name in self.joint_names])
        self.leg_action_min, self.leg_action_max = -self.clip_actions, self.clip_actions
        margin = float(env.get("g1_target_limit_margin_rad", 0.0))
        if margin > 0:
            limits = self.model.jnt_range[self.joint_ids[self.leg_indices]]
            defaults = self.default_q[self.leg_indices]
            self.leg_action_min = np.maximum(-self.clip_actions, (limits[:, 0] + margin - defaults) / self.action_scale)
            self.leg_action_max = np.minimum(self.clip_actions, (limits[:, 1] - margin - defaults) / self.action_scale)
            if (self.leg_action_min > 0).any() or (self.leg_action_max < 0).any():
                raise ValueError("Default G1 leg pose lies outside the action bounds")
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids]
        self.dof_indices = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = []
        actuators = env["scene"]["robot"]["actuators"]
        for name, joint_id, dof_id in zip(self.joint_names, self.joint_ids, self.dof_indices):
            ids = np.flatnonzero(self.model.actuator_trnid[:, 0] == joint_id)
            if len(ids) != 1:
                raise ValueError(f"Expected one actuator for {name}")
            aid = int(ids[0])
            self.actuator_ids.append(aid)
            kp = joint_parameter(actuators, name, "stiffness")
            kd = joint_parameter(actuators, name, "damping")
            limit = joint_parameter(actuators, name, "effort_limit_sim")
            # Position servo with velocity feedback and a combined torque limit.
            # Remove XML joint damping so kd is not applied twice.
            self.model.dof_damping[dof_id] = 0.0
            self.model.dof_frictionloss[dof_id] = 0.0
            self.model.dof_armature[dof_id] = joint_parameter(actuators, name, "armature")
            self.model.actuator_biastype[aid] = mujoco.mjtBias.mjBIAS_AFFINE
            self.model.actuator_ctrllimited[aid] = False
            self.model.actuator_gainprm[aid, 0] = kp
            self.model.actuator_biasprm[aid, 1:3] = [-kp, -kd]
            self.model.actuator_forcelimited[aid] = True
            self.model.actuator_forcerange[aid] = [-limit, limit]

        # Match training's disabled self-collision and flat-ground material.
        material = env["domain_rand"]["events"]["physics_material"]
        if friction is None:
            if env.get("g1_profile") in MAT_PROFILES:
                friction = float(np.mean(list(map(float, material["params"]["dynamic_friction_range"]))))
            else:
                friction = float(material["params"]["static_friction_range"][0])
        self.friction = friction
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid] == 0 and self.model.geom_conaffinity[gid] == 0:
                continue
            is_ground = self.model.geom_bodyid[gid] == 0
            self.model.geom_contype[gid] = 1 if is_ground else 2
            self.model.geom_conaffinity[gid] = 2 if is_ground else 1
            self.model.geom_friction[gid, 0] = friction
        self.foot_ids = [mujoco.mj_name2id(self.model, mujoco.mjtObj.mjOBJ_BODY, f"{side}_ankle_roll_link")
                         for side in ("left", "right")]
        self.foot_spheres = [
            np.flatnonzero((self.model.geom_bodyid == bid)
                           & (self.model.geom_type == mujoco.mjtGeom.mjGEOM_SPHERE)
                           & (self.model.geom_contype != 0))
            for bid in self.foot_ids
        ]
        self.measure_footsteps = all(len(ids) == 4 for ids in self.foot_spheres)
        self.model.sensor_noise[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = [float(value) for value in init["pos"]]
        self.data.qpos[3:7] = [float(value) for value in init["rot"]]
        self.data.qpos[self.qpos_indices] = self.default_q
        self.data.ctrl[self.actuator_ids] = self.default_q
        mujoco.mj_forward(self.model, self.data)
        self.previous_action = np.zeros(29, dtype=np.float32)
        self.last_target_delta_rms = 0.0
        self.steps = 0
        first = self.observation()
        # Isaac Lab CircularBuffer fills every slot with the first observation.
        self.history = np.tile(first, (self.history_length, 1))

    def observation(self):
        phase = (self.steps * self.control_dt / self.gait_cycle + self.phase_offset) % 1.0
        phase_inputs = np.concatenate((np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase), self.phase_ratio))
        if self.phase_inputs_motion_only and not self.command.any():
            phase_inputs.fill(0.0)
        obs = np.concatenate([
            self.data.sensor("imu-pelvis-angular-velocity").data * self.obs_scales["ang_vel"],
            inverse_rotate(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0])) * self.obs_scales["projected_gravity"],
            self.command * self.obs_scales["commands"],
            (self.data.qpos[self.qpos_indices] - self.default_q) * self.obs_scales["joint_pos"],
            self.data.qvel[self.dof_indices] * self.obs_scales["joint_vel"],
            self.previous_action * self.obs_scales["actions"],
            phase_inputs,
        ]).astype(np.float32)
        if obs.shape != (102,):
            raise ValueError(f"Expected 102 observation values, got {obs.shape}")
        return np.clip(obs, -self.clip_obs, self.clip_obs)

    def step(self):
        if self.controller is not None:
            return self.step_controller()
        with torch.inference_mode():
            leg_action = self.policy(torch.from_numpy(self.history.reshape(1, 1020))).numpy()[0]
        if leg_action.shape != (12,) or not np.isfinite(leg_action).all():
            raise ValueError("Invalid policy output")
        if self.ankle_balance:
            leg_action = leg_action.copy()
            gravity = inverse_rotate(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
            gyro = self.data.sensor("imu-pelvis-angular-velocity").data
            pitch, roll = ankle_balance_offsets(gravity, gyro, self.ankle_balance)
            leg_action[self.pitch_action_ids] += pitch / self.action_scale
            leg_action[self.roll_action_ids] += roll / self.action_scale
        full_action = np.zeros(29, dtype=np.float32)
        full_action[self.leg_indices] = np.clip(leg_action, self.leg_action_min, self.leg_action_max)
        full_action = self.action_filter_alpha * full_action + (1.0 - self.action_filter_alpha) * self.previous_action
        self.last_target_delta_rms = float(self.action_scale * np.sqrt(np.mean(
            (full_action[self.leg_indices] - self.previous_action[self.leg_indices]) ** 2)))
        target = self.default_q + self.action_scale * full_action
        self.data.ctrl[self.actuator_ids] = target
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("MuJoCo state became non-finite")
        self.previous_action = full_action
        self.steps += 1
        self.history[:-1] = self.history[1:]
        self.history[-1] = self.observation()

    @torch.inference_mode()
    def step_controller(self):
        gyro = self.data.sensor("imu-pelvis-angular-velocity").data
        gravity = inverse_rotate(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        q, dq = self.data.qpos[self.qpos_indices], self.data.qvel[self.dof_indices]
        inputs = [torch.as_tensor(v, dtype=torch.float32) for v in (gyro, gravity, self.command, q, dq)]
        target = self.controller(*inputs).numpy()
        full_action = self.controller.previous_action.numpy().copy()
        self.last_target_delta_rms = float(np.sqrt(np.mean(
            ((full_action - self.previous_action)[self.leg_indices] * self.action_scale) ** 2)))
        self.previous_action = full_action
        self.data.ctrl[self.actuator_ids] = target
        for _ in range(self.decimation):
            mujoco.mj_step(self.model, self.data)
        self.steps += 1
        if not np.isfinite(self.data.qpos).all() or not np.isfinite(self.data.qvel).all():
            raise FloatingPointError("MuJoCo state became non-finite")

    def metrics(self):
        gravity = inverse_rotate(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1.0, 1.0))))
        velocity = inverse_rotate(self.data.qpos[3:7], self.data.qvel[:3])
        w, x, y, z = self.data.qpos[3:7]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        yaw_velocity = math.cos(yaw) * self.data.qvel[0] + math.sin(yaw) * self.data.qvel[1]
        arm_error = np.abs(self.data.qpos[self.qpos_indices[self.arm_indices]] - self.default_q[self.arm_indices]).mean()
        return {
            "time_s": float(self.data.time), "root_height_m": float(self.data.qpos[2]),
            "body_forward_velocity_m_s": float(velocity[0]), "tilt_deg": tilt,
            "yaw_forward_velocity_m_s": float(yaw_velocity),
            "yaw_lateral_velocity_m_s": float(-math.sin(yaw) * self.data.qvel[0] + math.cos(yaw) * self.data.qvel[1]),
            "yaw_rate_rad_s": float((self.data.xmat[self.model.body("pelvis").id].reshape(3, 3)
                                     @ self.data.sensor("imu-pelvis-angular-velocity").data)[2]),
            "arm_mean_error_rad": float(arm_error), "world_x_m": float(self.data.qpos[0]),
            "world_y_m": float(self.data.qpos[1]), "yaw_rad": yaw,
            "leg_joint_speed_rms_rad_s": float(np.sqrt(np.mean(self.data.qvel[self.dof_indices[self.leg_indices]] ** 2))),
            "target_delta_rms_rad": self.last_target_delta_rms,
        }

    def foot_metrics(self, yaw):
        # xmat column 0 is the projected direction from the heel to the toe.
        forward = self.data.xmat[self.foot_ids].reshape(2, 3, 3)[:, :, 0]
        absolute_yaw = np.arctan2(forward[:, 1], forward[:, 0])
        relative = np.rad2deg((absolute_yaw - yaw + np.pi) % (2 * np.pi) - np.pi)
        touching = set(self.data.contact.geom[:self.data.ncon].reshape(-1))
        height = [max(0.0, float((self.data.geom_xpos[ids, 2] - self.model.geom_size[ids, 0]).min()))
                  for ids in self.foot_spheres]
        return relative.tolist(), height, [any(gid in touching for gid in ids) for ids in self.foot_spheres]

    def sole_lateral_geometry(self, yaw):
        axis = np.array([-math.sin(yaw), math.cos(yaw)])
        centers = self.data.geom_xpos[self.foot_spheres, :2] @ axis
        radii = self.model.geom_size[self.foot_spheres, 0]
        width = centers[0].mean() - centers[1].mean()
        gap = (centers[0] - radii[0]).min() - (centers[1] + radii[1]).max()
        return float(width), float(gap)


def summarize_footsteps(samples, dt):
    """Report signed stance heading and peaks of finished swings on flat ground."""
    stance_yaw = [[], []]
    swing_peaks = [[], []]
    was_contact = [False, False]
    air_steps = [0, 0]
    peak = [0.0, 0.0]
    widths, gaps, touchdown_widths = [], [], []
    for sample in samples:
        yaw, heights, contact = sample["feet"]
        geometry = sample.get("sole_geometry")
        if geometry is not None:
            width, gap = geometry
            widths.append(width * 100)
            gaps.append(gap * 100)
        for foot in range(2):
            if contact[foot]:
                stance_yaw[foot].append(yaw[foot])
                if air_steps[foot] * dt >= 0.06 and peak[foot] >= 0.012:
                    swing_peaks[foot].append(peak[foot] * 100)
                    if geometry is not None:
                        touchdown_widths.append(width * 100)
                was_contact[foot], air_steps[foot], peak[foot] = True, 0, 0.0
            elif was_contact[foot]:
                air_steps[foot] += 1
                peak[foot] = max(peak[foot], heights[foot])
    peaks = swing_peaks[0] + swing_peaks[1]
    yaw = stance_yaw[0] + stance_yaw[1]
    return {
        "left_stance_yaw_mean_deg": float(np.mean(stance_yaw[0])) if stance_yaw[0] else None,
        "right_stance_yaw_mean_deg": float(np.mean(stance_yaw[1])) if stance_yaw[1] else None,
        "stance_yaw_abs_p95_deg": float(np.percentile(np.abs(yaw), 95)) if yaw else None,
        "completed_swings": [len(p) for p in swing_peaks],
        "swing_peak_median_cm": float(np.median(peaks)) if peaks else None,
        "swing_peak_p95_cm": float(np.percentile(peaks, 95)) if peaks else None,
        "sole_width_p05_cm": float(np.percentile(widths, 5)) if widths else None,
        "sole_width_median_cm": float(np.median(widths)) if widths else None,
        "sole_inner_gap_p05_cm": float(np.percentile(gaps, 5)) if gaps else None,
        "touchdown_width_median_cm": float(np.median(touchdown_widths)) if touchdown_widths else None,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "assets/g1_29dof/scene_29dof.xml")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--command-x", type=float, help="Initial forward speed (default 0.5, or 0 with --keyboard)")
    parser.add_argument("--command-y", type=float, default=0.0)
    parser.add_argument("--command-yaw", type=float, default=0.0, help="Yaw rate in rad/s")
    parser.add_argument("--keyboard", action="store_true", help="Adjust variable commands in the MuJoCo window")
    parser.add_argument("--friction", type=float, help="Override the flat-ground sliding friction for evaluation")
    parser.add_argument("--integrator", choices=["Euler", "implicitfast"], help="Override saved integrator for diagnostics")
    parser.add_argument("--report", type=Path, help="Optional report path; default is inside the run's exported folder")
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be positive")
    if args.friction is not None and (not math.isfinite(args.friction) or args.friction <= 0):
        parser.error("--friction must be finite and positive")
    if args.keyboard and (args.headless or args.export_only):
        parser.error("--keyboard requires the MuJoCo viewer")
    checkpoint = args.checkpoint.resolve()
    if not checkpoint.is_file():
        available = sorted(checkpoint.parent.glob("model_*.pt"), key=lambda p: p.stat().st_mtime)
        raise FileNotFoundError(f"Checkpoint not found: {checkpoint}. Latest available: {available[-1] if available else 'none'}")
    run = checkpoint.parent
    env = load_yaml(run / "params/env.yaml")
    settings = None
    command_x = args.command_x if args.command_x is not None else (0.0 if args.keyboard else 0.5)
    command = (command_x, args.command_y, args.command_yaw)
    profile = env.get("g1_profile")
    if profile in VARIABLE_COMMAND_PROFILES:
        settings = json.loads((run / f"params/{profile}_settings.json").read_text())
        command = fixed_v7_command(command, settings)
    elif args.command_y or args.command_yaw or args.keyboard:
        parser.error("Lateral, yaw, or keyboard commands require a v7, v8 or v9 checkpoint")
    if args.integrator:
        env["g1_mujoco_integrator"] = args.integrator
    agent = load_yaml(run / "params/agent.yaml")
    layout = json.loads((run / "control_layout.json").read_text())
    torch.set_num_threads(1)
    export_dir = run / "exported"
    policy = export_actor(checkpoint, agent, export_dir / "g1_guard_policy.pt")
    if args.export_only and settings is None:
        return
    simulation = GuardSimulation(policy, env, layout, args.model.resolve(), *command, friction=args.friction)
    if settings is not None:
        controller = torch.jit.script(G1DeploymentPolicy(policy, simulation, settings).eval())
        deployment_path = export_dir / f"g1_{profile}_controller.pt"
        torch.jit.save(controller, str(deployment_path))
        meta = {"checkpoint": checkpoint.name, "sample_period_s": simulation.control_dt,
                "joint_names_input_and_output": simulation.joint_names,
                "inputs": ["body_gyro_rad_s", "body_projected_unit_gravity",
                           "body_vx_vy_yaw_rate", "joint_position_rad", "joint_velocity_rad_s"],
                "output": "joint_position_targets_rad",
                "command_ranges": settings["ranges"], "command_deadband": settings["deadband"],
                "phase_observations": "motion_only" if simulation.phase_inputs_motion_only else "continuous",
                "default_joint_positions_rad": simulation.default_q.tolist(),
                "actuator_pd": {key: [joint_parameter(env["scene"]["robot"]["actuators"], name, key)
                                      for name in simulation.joint_names]
                                for key in ("stiffness", "damping", "effort_limit_sim")},
                "requires_reset_before_first_control_tick": True}
        deployment_path.with_suffix(".json").write_text(json.dumps(meta, indent=2))
        simulation.controller = torch.jit.load(str(deployment_path), map_location="cpu")
    if args.export_only:
        return
    print(f"[INFO] MuJoCo {mujoco.__version__}: 12 leg actions, 29-joint control, {simulation.control_dt:.3f}s control period", flush=True)
    print(f"[INFO] Command: {command}; duration: {args.duration}s", flush=True)
    keyboard = MujocoKeyboard(command, settings) if args.keyboard else None
    if keyboard is not None:
        print("[KEYBOARD] W/S: vx ±0.05 m/s, A/D: vy ±0.05 m/s, "
              "Q/E: yaw ±0.10 rad/s, X: zero command. Commands persist until changed.", flush=True)
    context = contextlib.nullcontext(None)
    if not args.headless:
        from mujoco import viewer as mujoco_viewer

        context = mujoco_viewer.launch_passive(
            simulation.model, simulation.data, key_callback=keyboard.on_key if keyboard else None)
    samples = []
    fallen = False
    with context as viewer:
        if viewer is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = simulation.model.body("pelvis").id
            viewer.cam.distance = 3.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -15.0
        while simulation.data.time < args.duration:
            if viewer is not None and not viewer.is_running():
                break
            start = time.perf_counter()
            if keyboard is not None:
                keyboard.update(simulation.command)
            simulation.step()
            row = simulation.metrics()
            if simulation.measure_footsteps:
                row["feet"] = simulation.foot_metrics(row["yaw_rad"])
                row["sole_geometry"] = simulation.sole_lateral_geometry(row["yaw_rad"])
            samples.append(row)
            if viewer is not None:
                viewer.sync()
            if simulation.steps % 50 == 0:
                print(f"[STATE] t={row['time_s']:.1f}s height={row['root_height_m']:.3f}m vx={row['body_forward_velocity_m_s']:.3f}m/s tilt={row['tilt_deg']:.1f}deg", flush=True)
            if row["root_height_m"] < 0.40 or row["tilt_deg"] > 60.0:
                fallen = True
                print("[RESULT] Fall detected; stopping simulation.", flush=True)
                break
            if viewer is not None:
                time.sleep(max(0.0, simulation.control_dt - (time.perf_counter() - start)))
    report = {
        "checkpoint": str(checkpoint), "requested_duration_s": args.duration,
        "command_x_m_s": command[0], "command_y_m_s": command[1], "command_yaw_rad_s": command[2],
        "input_mode": "keyboard" if args.keyboard else "fixed",
        "final_command": simulation.command.tolist(),
        "fallen": fallen, "friction": simulation.friction,
        "integrator": simulation.integrator, "action_filter_alpha": simulation.action_filter_alpha,
        "final": simulation.metrics(),
        "mean_forward_velocity_m_s": float(np.mean([row["body_forward_velocity_m_s"] for row in samples])) if samples else None,
        "mean_arm_error_rad": float(np.mean([row["arm_mean_error_rad"] for row in samples])) if samples else None,
        "min_root_height_m": min((row["root_height_m"] for row in samples), default=None),
    }
    settled = samples[min(100, len(samples) // 2):]
    if simulation.measure_footsteps:
        report["footsteps"] = summarize_footsteps(settled, simulation.control_dt)
    report["settled_means"] = {key: float(np.mean([row[key] for row in settled])) for key in (
        "body_forward_velocity_m_s", "yaw_forward_velocity_m_s", "yaw_lateral_velocity_m_s", "yaw_rate_rad_s",
        "leg_joint_speed_rms_rad_s", "target_delta_rms_rad")} if settled else {}
    report_path = args.report or export_dir / "g1_guard_sim2sim_last_run.json"
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[RESULT] " + json.dumps(report), flush=True)
    print(f"[INFO] Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
