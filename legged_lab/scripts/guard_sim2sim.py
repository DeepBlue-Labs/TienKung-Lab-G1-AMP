"""Export the fixed-arm guard actor and evaluate it in MuJoCo (no Isaac Sim)."""

import argparse
import contextlib
import json
import math
import re
import time
from pathlib import Path

import mujoco
import numpy as np
import torch
from torch import nn
import yaml


# Same articulation observation order used by the original sim2sim.py.
ISAAC_JOINT_NAMES = [
    "hip_roll_l_joint", "hip_roll_r_joint",
    "shoulder_pitch_l_joint", "shoulder_pitch_r_joint",
    "hip_pitch_l_joint", "hip_pitch_r_joint",
    "shoulder_roll_l_joint", "shoulder_roll_r_joint",
    "hip_yaw_l_joint", "hip_yaw_r_joint",
    "shoulder_yaw_l_joint", "shoulder_yaw_r_joint",
    "knee_pitch_l_joint", "knee_pitch_r_joint",
    "elbow_pitch_l_joint", "elbow_pitch_r_joint",
    "ankle_pitch_l_joint", "ankle_pitch_r_joint",
    "ankle_roll_l_joint", "ankle_roll_r_joint",
]


def load_yaml(path):
    # Saved Isaac Lab YAML contains Python tags; BaseLoader treats them as data.
    return yaml.load(path.read_text(encoding="utf-8"), Loader=yaml.BaseLoader)


def export_actor(checkpoint, agent, output):
    from rsl_rl.utils.utils import Normalizer

    if agent["empirical_normalization"].lower() != "false":
        raise ValueError("This entry supports the guard_v1 unnormalized actor only")
    if agent["policy"]["class_name"] != "ActorCritic":
        raise ValueError("Expected the feed-forward guard_v1 ActorCritic")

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
    if state["0.weight"].shape[1] != 750 or state["6.weight"].shape[0] != 12:
        raise ValueError("Expected guard_v1 actor: 750 observations -> 12 leg actions")
    if any(not torch.isfinite(value).all() for value in state.values()):
        raise ValueError("Checkpoint actor contains non-finite weights")

    scripted = torch.jit.script(actor)
    probe = torch.randn(4, 750, generator=torch.Generator().manual_seed(42)) * 0.1
    with torch.inference_mode():
        torch.testing.assert_close(scripted(probe), actor(probe), rtol=1e-6, atol=1e-6)
    output.parent.mkdir(parents=True, exist_ok=True)
    torch.jit.save(scripted, str(output))
    print(f"[INFO] Checkpoint iteration: {saved['iter']}", flush=True)
    print(f"[INFO] Exported 750 -> 12 actor: {output}", flush=True)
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


class GuardSimulation:
    def __init__(self, policy, env, layout, model_path, command_x):
        self.policy = policy
        self.cfg = env
        self.layout = layout
        self.model = mujoco.MjModel.from_xml_path(str(model_path))
        self.model.opt.timestep = float(env["sim"]["dt"])
        self.decimation = int(env["sim"]["decimation"])
        self.control_dt = self.model.opt.timestep * self.decimation
        self.history_length = int(env["robot"]["actor_obs_history_length"])
        if self.history_length != 10 or self.model.nu != 20:
            raise ValueError("Expected 10 history frames and 20 articulated actuators")
        self.action_scale = float(env["robot"]["action_scale"])
        self.obs_scales = {key: float(value) for key, value in env["normalization"]["obs_scales"].items()}
        self.clip_obs = float(env["normalization"]["clip_observations"])
        self.clip_actions = float(env["normalization"]["clip_actions"])
        self.command = np.array([command_x, 0.0, 0.0], dtype=np.float32)
        self.gait_cycle = float(env["gait"]["gait_cycle"])
        self.phase_offset = np.array([
            float(env["gait"]["gait_phase_offset_l"]),
            float(env["gait"]["gait_phase_offset_r"]),
        ])
        self.phase_ratio = np.array([
            float(env["gait"]["gait_air_ratio_l"]),
            float(env["gait"]["gait_air_ratio_r"]),
        ], dtype=np.float32)
        self.leg_indices = [ISAAC_JOINT_NAMES.index(name) for name in layout["leg_action_joint_names"]]
        self.arm_indices = [ISAAC_JOINT_NAMES.index(name) for name in layout["guard_arm_pose_rad"]]
        if len(set(self.leg_indices)) != 12 or len(set(self.arm_indices)) != 8:
            raise ValueError("Invalid saved control_layout.json")

        init = env["scene"]["robot"]["init_state"]
        defaults = {name: float(value) for name, value in init["joint_pos"].items()}
        for name, value in layout["guard_arm_pose_rad"].items():
            if not math.isclose(defaults[name], float(value), abs_tol=1e-6):
                raise ValueError(f"Saved arm pose and env.yaml differ for {name}")
        self.default_q = np.array([defaults[name] for name in ISAAC_JOINT_NAMES])
        self.joint_ids = np.array([self.model.joint(name).id for name in ISAAC_JOINT_NAMES])
        self.qpos_indices = self.model.jnt_qposadr[self.joint_ids]
        self.dof_indices = self.model.jnt_dofadr[self.joint_ids]
        self.actuator_ids = []
        actuators = env["scene"]["robot"]["actuators"]
        for name, joint_id, dof_id in zip(ISAAC_JOINT_NAMES, self.joint_ids, self.dof_indices):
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
            self.model.actuator_gainprm[aid, 0] = kp
            self.model.actuator_biasprm[aid, 1:3] = [-kp, -kd]
            self.model.actuator_forcelimited[aid] = True
            self.model.actuator_forcerange[aid] = [-limit, limit]

        # Match training's disabled self-collision and flat-ground material.
        material = env["domain_rand"]["events"]["physics_material"]
        friction = float(material["params"]["static_friction_range"][0])
        for gid in range(self.model.ngeom):
            if self.model.geom_contype[gid] == 0 and self.model.geom_conaffinity[gid] == 0:
                continue
            is_ground = self.model.geom_bodyid[gid] == 0
            self.model.geom_contype[gid] = 1 if is_ground else 2
            self.model.geom_conaffinity[gid] = 2 if is_ground else 1
            self.model.geom_friction[gid, 0] = friction
        self.model.sensor_noise[:] = 0.0
        self.data = mujoco.MjData(self.model)
        self.data.qpos[:3] = [float(value) for value in init["pos"]]
        self.data.qpos[3:7] = [float(value) for value in init["rot"]]
        self.data.qpos[self.qpos_indices] = self.default_q
        self.data.ctrl[self.actuator_ids] = self.default_q
        mujoco.mj_forward(self.model, self.data)
        self.previous_action = np.zeros(20, dtype=np.float32)
        self.steps = 0
        first = self.observation()
        # Isaac Lab CircularBuffer fills every slot with the first observation.
        self.history = np.tile(first, (self.history_length, 1))

    def observation(self):
        phase = (self.steps * self.control_dt / self.gait_cycle + self.phase_offset) % 1.0
        obs = np.concatenate([
            self.data.sensor("angular-velocity").data * self.obs_scales["ang_vel"],
            inverse_rotate(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0])) * self.obs_scales["projected_gravity"],
            self.command * self.obs_scales["commands"],
            (self.data.qpos[self.qpos_indices] - self.default_q) * self.obs_scales["joint_pos"],
            self.data.qvel[self.dof_indices] * self.obs_scales["joint_vel"],
            self.previous_action * self.obs_scales["actions"],
            np.sin(2.0 * np.pi * phase), np.cos(2.0 * np.pi * phase), self.phase_ratio,
        ]).astype(np.float32)
        if obs.shape != (75,):
            raise ValueError(f"Expected 75 observation values, got {obs.shape}")
        return np.clip(obs, -self.clip_obs, self.clip_obs)

    def step(self):
        with torch.inference_mode():
            leg_action = self.policy(torch.from_numpy(self.history.reshape(1, 750))).numpy()[0]
        if leg_action.shape != (12,) or not np.isfinite(leg_action).all():
            raise ValueError("Invalid policy output")
        full_action = np.zeros(20, dtype=np.float32)
        full_action[self.leg_indices] = np.clip(leg_action, -self.clip_actions, self.clip_actions)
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

    def metrics(self):
        gravity = inverse_rotate(self.data.qpos[3:7], np.array([0.0, 0.0, -1.0]))
        tilt = math.degrees(math.acos(float(np.clip(-gravity[2], -1.0, 1.0))))
        velocity = inverse_rotate(self.data.qpos[3:7], self.data.qvel[:3])
        arm_error = np.abs(self.data.qpos[self.qpos_indices[self.arm_indices]] - self.default_q[self.arm_indices]).mean()
        return {
            "time_s": float(self.data.time), "root_height_m": float(self.data.qpos[2]),
            "body_forward_velocity_m_s": float(velocity[0]), "tilt_deg": tilt,
            "arm_mean_error_rad": float(arm_error), "world_x_m": float(self.data.qpos[0]),
        }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--checkpoint", type=Path, required=True)
    parser.add_argument("--model", type=Path, default=Path(__file__).resolve().parents[1] / "assets/tienkung2_lite/mjcf/tienkung.xml")
    parser.add_argument("--duration", type=float, default=30.0)
    parser.add_argument("--headless", action="store_true")
    parser.add_argument("--export-only", action="store_true")
    parser.add_argument("--command-x", type=float, default=0.5)
    args = parser.parse_args()
    if args.duration <= 0:
        parser.error("--duration must be positive")
    checkpoint = args.checkpoint.resolve()
    run = checkpoint.parent
    env = load_yaml(run / "params/env.yaml")
    agent = load_yaml(run / "params/agent.yaml")
    layout = json.loads((run / "control_layout.json").read_text())
    torch.set_num_threads(1)
    export_dir = run / "exported"
    policy = export_actor(checkpoint, agent, export_dir / "guard_policy.pt")
    if args.export_only:
        return
    simulation = GuardSimulation(policy, env, layout, args.model.resolve(), args.command_x)
    print(f"[INFO] MuJoCo {mujoco.__version__}: 12 leg actions, 20-joint control, {simulation.control_dt:.3f}s control period", flush=True)
    print(f"[INFO] Command: [{args.command_x}, 0, 0]; duration: {args.duration}s", flush=True)
    context = contextlib.nullcontext(None)
    if not args.headless:
        from mujoco import viewer as mujoco_viewer

        context = mujoco_viewer.launch_passive(simulation.model, simulation.data)
    samples = []
    fallen = False
    with context as viewer:
        if viewer is not None:
            viewer.cam.type = mujoco.mjtCamera.mjCAMERA_TRACKING
            viewer.cam.trackbodyid = simulation.model.body("Base_link").id
            viewer.cam.distance = 3.0
            viewer.cam.azimuth = 135.0
            viewer.cam.elevation = -15.0
        while simulation.data.time < args.duration:
            if viewer is not None and not viewer.is_running():
                break
            start = time.perf_counter()
            simulation.step()
            row = simulation.metrics()
            samples.append(row)
            if viewer is not None:
                viewer.sync()
            if simulation.steps % 50 == 0:
                print(f"[STATE] t={row['time_s']:.1f}s height={row['root_height_m']:.3f}m vx={row['body_forward_velocity_m_s']:.3f}m/s tilt={row['tilt_deg']:.1f}deg", flush=True)
            if row["root_height_m"] < 0.55 or row["tilt_deg"] > 60.0:
                fallen = True
                print("[RESULT] Fall detected; stopping simulation.", flush=True)
                break
            if viewer is not None:
                time.sleep(max(0.0, simulation.control_dt - (time.perf_counter() - start)))
    report = {
        "checkpoint": str(checkpoint), "requested_duration_s": args.duration,
        "command_x_m_s": args.command_x, "fallen": fallen,
        "final": simulation.metrics(),
        "mean_forward_velocity_m_s": float(np.mean([row["body_forward_velocity_m_s"] for row in samples])) if samples else None,
        "mean_arm_error_rad": float(np.mean([row["arm_mean_error_rad"] for row in samples])) if samples else None,
        "min_root_height_m": min((row["root_height_m"] for row in samples), default=None),
    }
    report_path = export_dir / "guard_sim2sim_last_run.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print("[RESULT] " + json.dumps(report), flush=True)
    print(f"[INFO] Report: {report_path}", flush=True)


if __name__ == "__main__":
    main()
