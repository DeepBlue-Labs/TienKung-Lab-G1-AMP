"""Fixed-arm guard + lower-body AMP."""

import argparse
import copy
import json
import os
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description="TienKung guard walking")
parser.add_argument("--mode", choices=["pose", "train", "play"], default="train")
parser.add_argument("--num_envs", type=int, default=None)
parser.add_argument("--max_iterations", type=int, default=5000)
parser.add_argument("--run_name", default="guard_v1")
parser.add_argument("--load_run", default=".*guard_v1")
parser.add_argument("--checkpoint", default="model_.*.pt")
parser.add_argument("--seed", type=int, default=42)
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()

if args.mode == "pose" and args.headless:
    parser.error("--mode pose needs a window; remove --headless")
if args.num_envs is not None and args.num_envs <= 0:
    parser.error("--num_envs must be positive")
if args.max_iterations <= 0:
    parser.error("--max_iterations must be positive")

app_launcher = AppLauncher(args)
simulation_app = app_launcher.app

import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path

from legged_lab.envs.tienkung.tienkung_env import TienKungEnv
from legged_lab.envs.tienkung.walk_cfg import (
    TienKungWalkAgentCfg,
    TienKungWalkFlatEnvCfg,
)
from rsl_rl.runners import AmpOnPolicyRunner

ROOT = Path(__file__).resolve().parents[2]

# 架拳角度，单位：弧度。先预览，再决定是否调整。
GUARD_POSE = {
    "shoulder_pitch_l_joint": -0.60,
    "shoulder_roll_l_joint": 0.10,
    "shoulder_yaw_l_joint": -0.20,
    "elbow_pitch_l_joint": -2.00,
    "shoulder_pitch_r_joint": -0.60,
    "shoulder_roll_r_joint": -0.10,
    "shoulder_yaw_r_joint": 0.20,
    "elbow_pitch_r_joint": -2.00,
}

# 原 AMP：
# q_arm(8), q_leg(12), dq_arm(8), dq_leg(12), hands(6), feet(6)
# 将上肢相关特征置零，保留原来的 52 维存储格式。
AMP_MASK = ((0, 8), (20, 28), (40, 46))


def prepare_expert():
    folder = ROOT / "legged_lab/envs/tienkung/datasets/motion_amp_expert"
    source = folder / "walk.txt"
    target = folder / "walk_guard_lower.txt"

    motion = json.loads(source.read_text(encoding="utf-8"))
    if not motion.get("Frames"):
        raise ValueError(f"No expert frames: {source}")

    for i, frame in enumerate(motion["Frames"]):
        if len(frame) != 52:
            raise ValueError(
                f"Expert frame {i}: expected 52 values, got {len(frame)}"
            )
        for start, stop in AMP_MASK:
            frame[start:stop] = [0.0] * (stop - start)

    target.write_text(
        json.dumps(motion, allow_nan=False),
        encoding="utf-8",
    )
    print(f"[INFO] Lower-body expert: {target}", flush=True)
    return str(target)


def make_configs():
    cfg = copy.deepcopy(TienKungWalkFlatEnvCfg())
    agent = copy.deepcopy(TienKungWalkAgentCfg())

    cfg.scene.num_envs = args.num_envs or (
        4096 if args.mode == "train" else 1
    )
    cfg.scene.seed = args.seed
    cfg.scene.terrain_type = "plane"
    cfg.scene.terrain_generator = None
    cfg.scene.max_episode_length_s = 20.0
    cfg.noise.add_noise = False
    cfg.domain_rand.action_delay.enable = False

    # 第一版：固定 0.5 m/s 直行。
    cfg.commands.rel_standing_envs = 0.0
    cfg.commands.rel_heading_envs = 0.0
    cfg.commands.heading_command = False
    cfg.commands.debug_vis = False
    cfg.commands.ranges.lin_vel_x = (0.5, 0.5)
    cfg.commands.ranges.lin_vel_y = (0.0, 0.0)
    cfg.commands.ranges.ang_vel_z = (0.0, 0.0)

    events = cfg.domain_rand.events
    if events.physics_material is not None:
        events.physics_material.params.update(
            static_friction_range=(0.8, 0.8),
            dynamic_friction_range=(0.6, 0.6),
            restitution_range=(0.0, 0.0),
        )
    events.add_base_mass = None
    events.push_robot = None

    events.reset_base.params["pose_range"] = {
        "x": (0.0, 0.0),
        "y": (0.0, 0.0),
        "yaw": (0.0, 0.0),
    }
    events.reset_base.params["velocity_range"] = {
        name: (0.0, 0.0)
        for name in ("x", "y", "z", "roll", "pitch", "yaw")
    }
    events.reset_robot_joints.params.update(
        position_range=(1.0, 1.0),
        velocity_range=(0.0, 0.0),
    )

    # 将双臂默认姿态设为架拳。
    cfg.scene.robot.init_state.joint_pos.update(GUARD_POSE)

    # 提高双臂保持目标姿态的能力。
    cfg.scene.robot.actuators["arms"].stiffness = {
        "shoulder_pitch_.*_joint": 60.0,
        "shoulder_roll_.*_joint": 40.0,
        "shoulder_yaw_.*_joint": 30.0,
        "elbow_pitch_.*_joint": 40.0,
    }
    cfg.scene.robot.actuators["arms"].damping = {
        "shoulder_pitch_.*_joint": 3.0,
        "shoulder_roll_.*_joint": 2.5,
        "shoulder_yaw_.*_joint": 2.0,
        "elbow_pitch_.*_joint": 3.0,
    }

    agent.seed = args.seed
    agent.resume = False
    agent.max_iterations = args.max_iterations
    agent.run_name = args.run_name
    agent.experiment_name = "guard_walk"
    agent.logger = "tensorboard"

    # 策略只输出双腿的 12 个动作。
    agent.min_normalized_std = [0.05] * 12

    if args.mode != "pose":
        agent.amp_motion_files = [prepare_expert()]

    return cfg, agent


class GuardWalkEnv(TienKungEnv):
    def init_buffers(self):
        # 保留原来的 20 关节观测、动作历史和奖励计算。
        super().init_buffers()

        self.guard_leg_ids = (
            list(self.left_leg_ids) + list(self.right_leg_ids)
        )
        if (
            len(self.guard_leg_ids) != 12
            or len(set(self.guard_leg_ids)) != 12
        ):
            raise ValueError("Expected twelve distinct leg joints")

        # 对策略暴露的动作数为 12。
        self.num_actions = 12

    def step(self, actions):
        if actions.shape != (self.num_envs, 12):
            raise ValueError(
                f"Expected actions ({self.num_envs}, 12), "
                f"got {actions.shape}"
            )

        # 将腿部动作映射回原来的 20 关节控制向量。
        full_actions = torch.zeros_like(self.action)
        full_actions[:, self.guard_leg_ids] = actions

        # 手臂动作始终为零：
        # target = default_joint_pos，即上面设置的架拳目标。
        obs, rewards, dones, infos = super().step(full_actions)

        arm_ids = list(self.left_arm_ids) + list(self.right_arm_ids)
        error = (
            self.robot.data.joint_pos[:, arm_ids]
            - self.robot.data.default_joint_pos[:, arm_ids]
        )
        infos.setdefault("log", {})["Guard/arm_error_rad"] = (
            error.abs().mean()
        )
        infos["log"]["Guard/forward_velocity"] = (
            self.robot.data.root_lin_vel_b[:, 0].mean()
        )
        return obs, rewards, dones, infos

    def reset(self, env_ids):
        super().reset(env_ids)
        self.gait_phase[env_ids] = self.phase_offset[env_ids] % 1.0

    def get_amp_obs_for_expert_trans(self):
        obs = super().get_amp_obs_for_expert_trans().clone()
        if obs.shape[-1] != 52:
            raise ValueError(
                f"Expected 52 AMP features, got {obs.shape[-1]}"
            )

        # 与参考数据采用完全相同的屏蔽规则。
        for start, stop in AMP_MASK:
            obs[:, start:stop] = 0.0
        return obs


def main():
    os.chdir(ROOT)
    cfg, agent = make_configs()
    env = GuardWalkEnv(cfg, args.headless)

    if args.mode == "pose":
        print(
            "[INFO] Static pose preview only; "
            "this does not test balance.",
            flush=True,
        )
        q = env.robot.data.default_joint_pos.clone()
        dq = torch.zeros_like(q)
        root = env.robot.data.root_state_w.clone()
        root[:, 7:] = 0.0

        while simulation_app.is_running():
            env.robot.write_root_state_to_sim(root)
            env.robot.write_joint_state_to_sim(q, dq)
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(env.physics_dt)
            env.sim.render()
        return

    log_root = ROOT / "logs/guard_walk"

    if args.mode == "train":
        log_dir = log_root / (
            f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
        )
        log_dir.mkdir(parents=True, exist_ok=True)

        dump_yaml(str(log_dir / "params/env.yaml"), cfg)
        dump_yaml(str(log_dir / "params/agent.yaml"), agent)

        layout = {
            "leg_action_joint_names": [
                env.robot.joint_names[i]
                for i in env.guard_leg_ids
            ],
            "guard_arm_pose_rad": GUARD_POSE,
            "amp_zeroed_slices": AMP_MASK,
        }
        (log_dir / "control_layout.json").write_text(
            json.dumps(layout, indent=2),
            encoding="utf-8",
        )

        print(
            f"[INFO] Training twelve leg actions; logs: {log_dir}",
            flush=True,
        )
        runner = AmpOnPolicyRunner(
            env,
            agent.to_dict(),
            log_dir=str(log_dir),
            device=agent.device,
        )
        runner.learn(
            num_learning_iterations=args.max_iterations,
            init_at_random_ep_len=False,
        )

    else:
        checkpoint = get_checkpoint_path(
            str(log_root),
            args.load_run,
            args.checkpoint,
        )
        runner = AmpOnPolicyRunner(
            env,
            agent.to_dict(),
            log_dir=None,
            device=agent.device,
        )
        runner.load(checkpoint, load_optimizer=False)
        policy = runner.get_inference_policy(device=env.device)

        print(
            f"[INFO] Loaded checkpoint: {checkpoint}",
            flush=True,
        )
        obs, _ = env.get_observations()

        while simulation_app.is_running():
            with torch.inference_mode():
                obs, _, _, _ = env.step(policy(obs))


if __name__ == "__main__":
    try:
        main()
    except KeyboardInterrupt:
        pass
    finally:
        simulation_app.close()