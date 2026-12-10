"""G1 29-DoF fixed-arm lower-body AMP: pose, smoke, train and play."""

import argparse
import json
import os
from contextlib import ExitStack
from datetime import datetime
from pathlib import Path

from isaaclab.app import AppLauncher

parser = argparse.ArgumentParser(description=__doc__)
parser.add_argument("--mode", choices=["pose", "smoke", "train", "play"], default="train")
parser.add_argument("--num_envs", type=int)
parser.add_argument("--max_iterations", type=int, default=5000)
parser.add_argument("--run_name")
parser.add_argument("--profile", choices=["v5", "v6", "v7", "v8", "v9"],
                    help="New training defaults to v7; v9 adds lateral placement and stop training")
parser.add_argument("--amp-mode", choices=["off", "after-walking"], help="Default: no style reward until sustained forward walking")
parser.add_argument("--amp-max-mix", type=float, help="Maximum AMP fraction after walking (default .05, at most .1)")
reward_variants = parser.add_mutually_exclusive_group()
reward_variants.add_argument("--ablate-foot-rewards", dest="reward_variant", action="store_const", const="off",
                             help="Set the three v9 foot placement, heading and height weights to zero")
reward_variants.add_argument("--soften-foot-rewards", dest="reward_variant", action="store_const", const="softened",
                             help="Use 85%% of the original v9 foot placement, heading and height weights")
reward_variants.add_argument("--steady-torso", dest="reward_variant", action="store_const", const="steady_torso",
                             help="Use TienKung-inspired torso and contact rewards with softened v9 foot weights")
reward_variants.add_argument("--mid-speed", dest="reward_variant", action="store_const", const="mid_speed",
                             help="Steady torso with sustained mid-speed walking and straight-command AMP")
parser.add_argument("--keep-checkpoints", type=int, default=3, help="Keep the newest N numbered checkpoints (default 3)")
parser.add_argument("--no-perturbations", action="store_true", help="Explicit flat environment with fixed initial state/material and no observation noise, pushes, mass randomization or action delay")
parser.add_argument("--report", type=Path, help="Save quantitative play metrics (requires finite --duration)")
parser.add_argument("--load_run")
parser.add_argument("--checkpoint", default="model_.*.pt")
parser.add_argument("--resume", type=Path, help="Continue a G1 checkpoint in a new run directory")
parser.add_argument("--seed", type=int, default=42)
parser.add_argument("--command-x", type=float, default=0.5)
parser.add_argument("--command-y", type=float, default=0.0)
parser.add_argument("--command-yaw", type=float, default=0.0, help="Yaw rate in rad/s")
parser.add_argument("--keyboard", action="store_true",
                    help="Control a variable-command checkpoint with W/S, A/D and Q/E in graphical play")
parser.add_argument("--render-every", type=int, default=8,
                    help="Refresh the graphical training viewport every N control steps")
parser.add_argument("--x-range", nargs=2, type=float, metavar=("MIN", "MAX"))
parser.add_argument("--y-range", nargs=2, type=float, metavar=("MIN", "MAX"))
parser.add_argument("--yaw-range", nargs=2, type=float, metavar=("MIN", "MAX"), help="Yaw rate interval in rad/s")
parser.add_argument("--terrain-height", type=float, help="Mild wave amplitude in meters; 0 selects flat ground")
parser.add_argument("--push-force", type=float, help="Horizontal push in newtons; 0 disables pushes")
parser.add_argument("--duration", type=float, default=0.0, help="Limit pose/play seconds; zero runs until closed")
AppLauncher.add_app_launcher_args(parser)
args = parser.parse_args()
if args.num_envs is not None and args.num_envs <= 0:
    parser.error("--num_envs must be positive")
if args.max_iterations <= 0 or args.duration < 0:
    parser.error("Invalid iterations or duration")
if args.keep_checkpoints < 1:
    parser.error("--keep-checkpoints must be positive")
if args.render_every < 1:
    parser.error("--render-every must be positive")
if args.amp_max_mix is not None and not 0 <= args.amp_max_mix <= 0.1:
    parser.error("--amp-max-mix must be between 0 and .1")
if args.report and (args.mode != "play" or args.duration <= 0):
    parser.error("--report requires --mode play and --duration > 0")
if args.keyboard and (args.mode != "play" or args.headless):
    parser.error("--keyboard requires graphical play without --headless")
if args.mode == "smoke" and args.num_envs is None:
    args.num_envs = 64
launcher = AppLauncher(args)
simulation_app = launcher.app

import torch
from isaaclab.utils.io import dump_yaml
from isaaclab_tasks.utils import get_checkpoint_path
from g1_guard_runner import G1AmpRunner
from g1_guard_cfg import make_configs, no_perturbation_audit, ROOT, ASSETS, V9_REWARD_VARIANTS
from g1_guard_common import GUARD_POSE
from g1_guard_commands import MAT_PROFILES, VARIABLE_COMMAND_PROFILES, make_mat_settings, make_v7_settings
from g1_guard_env import G1GuardEnv


def restore(runner, checkpoint, optimizer):
    runner.load(checkpoint, load_optimizer=optimizer)
    print(f"[INFO] Loaded G1 checkpoint: {checkpoint}", flush=True)


def main(resources):
    os.chdir(ROOT)
    checkpoint = None
    if args.mode == "play":
        checkpoint = Path(args.checkpoint)
        if checkpoint.is_absolute() and not checkpoint.is_file():
            raise FileNotFoundError(checkpoint)
        if not checkpoint.is_file():
            load_run = args.load_run or (f".*g1_guard_{args.profile}.*" if args.profile else ".*g1_guard_v[56789].*")
            checkpoint = Path(get_checkpoint_path(str(ROOT / "logs/g1_guard_walk"), load_run, args.checkpoint))
    saved_checkpoint = checkpoint or args.resume
    saved_v7 = None
    if saved_checkpoint:
        import yaml
        saved_env = yaml.load((saved_checkpoint.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        saved_profile = saved_env.get("g1_profile")
        if saved_profile not in ("v5", "v6", *VARIABLE_COMMAND_PROFILES):
            raise ValueError("Unsupported checkpoint profile")
        if args.profile and args.profile != saved_profile:
            raise ValueError(f"Requested {args.profile}, but checkpoint uses {saved_profile}")
        args.profile = saved_profile
        if args.reward_variant is None:
            saved_revision = saved_env.get("g1_reward_revision")
            args.reward_variant = next((name for name, (revision, _) in V9_REWARD_VARIANTS.items()
                                        if revision == saved_revision), None)
        saved_curriculum = json.loads((saved_checkpoint.parent / "params/curriculum_config.json").read_text())
        if args.amp_mode is None:
            args.amp_mode = saved_curriculum["amp_mode"]
        if args.amp_max_mix is None:
            args.amp_max_mix = saved_curriculum["amp_max_mix"]
        if saved_profile in VARIABLE_COMMAND_PROFILES:
            saved_v7 = json.loads((saved_checkpoint.parent / f"params/{saved_profile}_settings.json").read_text())
        if args.resume and saved_profile in MAT_PROFILES and saved_env.get("g1_no_perturbations") == "True":
            args.no_perturbations = True
    args.profile = args.profile or "v7"
    variable = args.profile in VARIABLE_COMMAND_PROFILES
    if args.keyboard:
        if not variable:
            raise ValueError("--keyboard requires a checkpoint trained with variable commands")
        args.command_x = args.command_y = args.command_yaw = 0.0
    args.run_name = args.run_name or f"g1_guard_{args.profile}"
    range_args = (args.x_range, args.y_range, args.yaw_range)
    if variable:
        defaults = saved_v7 or (make_mat_settings() if args.profile in MAT_PROFILES else make_v7_settings())
        ranges = [override if override is not None else default
                  for override, default in zip(range_args, defaults["ranges"])]
        if args.mode in ("train", "smoke"):
            if (args.command_x, args.command_y, args.command_yaw) != (0.5, 0.0, 0.0):
                raise ValueError("For variable-command training use --x-range, --y-range and --yaw-range")
            height = args.terrain_height if args.terrain_height is not None else defaults["terrain_amplitude_m"]
            force = args.push_force if args.push_force is not None else defaults["push_force_n"]
            if args.no_perturbations:
                height = force = 0.0
            args.v7_settings = make_v7_settings(ranges, height, force)
            if args.reward_variant == "mid_speed":
                if not ranges[0][0] <= 0.25 < 0.425 <= ranges[0][1]:
                    raise ValueError("Mid-speed training requires vx coverage from 0.25 to 0.425 m/s")
                args.v7_settings.update(mid_speed_range=[0.25, 0.425], long_episode_s=55.0, lead_in_s=8.0)
            if saved_v7 is not None and args.v7_settings != saved_v7:
                raise ValueError("Resume must keep the saved training intervals and perturbations")
        else:
            if any(x is not None for x in range_args):
                raise ValueError("For playback use --command-x/y/yaw; training intervals come from the checkpoint")
            make_v7_settings(ranges, args.terrain_height or 0.0, args.push_force or 0.0)
            args.v7_settings = defaults
    elif any(x is not None for x in (*range_args, args.terrain_height, args.push_force)) or args.command_y or args.command_yaw:
        raise ValueError("Variable commands and perturbations require profile v7, v8 or v9")
    cfg, agent = make_configs(args)
    if args.mode == "train" and not args.headless:
        cfg.g1_training_render_interval = args.render_every
    perturbation_audit = no_perturbation_audit(cfg) if not variable else {
        "mode": "variable_command", "sampled": cfg.g1_sample_commands, "settings": cfg.g1_v7_settings,
        "actual_terrain_amplitude_m": cfg.g1_terrain_amplitude_m, "actual_push_force_n": cfg.g1_push_force_n,
        "observation_noise": cfg.noise.add_noise,
        "static_friction_range": cfg.domain_rand.events.physics_material.params["static_friction_range"],
        "dynamic_friction_range": cfg.domain_rand.events.physics_material.params["dynamic_friction_range"],
    }
    print("[INFO] Environment audit: " + json.dumps(perturbation_audit), flush=True)
    if saved_checkpoint:
        for key in ("g1_reward_revision", "g1_algorithm_revision", "g1_reference_sha256"):
            if saved_env.get(key) != str(getattr(cfg, key)):
                raise ValueError(f"Saved {key} differs from current {args.profile}; do not restore incompatible training state")
        if saved_curriculum != cfg.g1_curriculum_config:
            raise ValueError("Saved curriculum differs; do not silently change resume/play settings")
    if args.mode not in ("pose",) and not Path(agent.amp_motion_files[0]).is_file():
        raise FileNotFoundError("First run: python legged_lab/scripts/g1_prepare_reference.py")
    env = G1GuardEnv(cfg, args.headless)
    if args.keyboard:
        from g1_guard_keyboard import KeyboardVelocityCommand
        env.command_generator = resources.enter_context(
            KeyboardVelocityCommand(env.command_generator.command, cfg.g1_v7_settings))
    obs, extras = env.get_observations()
    amp = env.get_amp_obs_for_expert_trans()
    if obs.shape != (env.num_envs, 1020) or amp.shape != (env.num_envs, 52):
        raise ValueError(f"Invalid interface: actor={obs.shape}, AMP={amp.shape}")
    print(f"[INFO] G1: 29 physical joints, 12 actions, actor {obs.shape}, critic {extras['observations']['critic'].shape}, AMP {amp.shape}", flush=True)
    if args.mode == "pose":
        print("[INFO] Kinematic pose preview; balance is not evaluated.", flush=True)
        q = env.robot.data.default_joint_pos.clone()
        root = env.robot.data.root_state_w.clone()
        root[:, 7:] = 0.0
        import time
        start = time.monotonic()
        while simulation_app.is_running() and (args.duration == 0 or time.monotonic() - start < args.duration):
            env.robot.write_root_state_to_sim(root)
            env.robot.write_joint_state_to_sim(q, torch.zeros_like(q))
            env.scene.write_data_to_sim()
            env.sim.forward()
            env.scene.update(env.physics_dt)
            env.sim.render()
        return

    if args.mode == "smoke":
        # Compare the two engines' forward kinematics at the same full pose.
        import mujoco
        import numpy as np
        model = mujoco.MjModel.from_xml_path(str(ASSETS / "g1_29dof.xml"))
        data = mujoco.MjData(model)
        data.qpos[:7] = env.robot.data.root_state_w[0, :7].cpu().numpy()
        for index, name in enumerate(env.robot.joint_names):
            data.qpos[model.jnt_qposadr[model.joint(name).id]] = env.robot.data.joint_pos[0, index].item()
        mujoco.mj_forward(model, data)
        feet = ["left_ankle_roll_link", "right_ankle_roll_link"]
        mj_feet = data.xpos[[model.body(name).id for name in feet]]
        isaac_feet = env.robot.data.body_pos_w[0, env.feet_body_ids].cpu().numpy()
        fk_error = float(np.max(np.abs(mj_feet - isaac_feet)))
        if fk_error > 0.001:
            raise ValueError(f"Isaac/MuJoCo foot kinematics differ by {fk_error:.6f} m")
        if getattr(cfg, "g1_phase_inputs_motion_only", False):
            command = env.command_generator.command
            previous = command[0].clone()
            for target in ((0.0, 0.0, 0.0), (0.2, 0.0, 0.0), (0.0, 0.1, 0.0), (0.0, 0.0, 0.2)):
                command[0] = command.new_tensor(target)
                actor_frame, critic_frame = env.compute_current_observations()
                start, end = actor_frame.shape[-1] - 6, actor_frame.shape[-1]
                torch.testing.assert_close(actor_frame[0, start:end], critic_frame[0, start:end])
                if bool(actor_frame[0, start:end].any()) != any(target):
                    raise AssertionError("G1 phase inputs must follow the current movement command")
            command[0] = previous
            print("[PASS] Phase inputs are zero at standstill and active for walking, lateral motion and turning.", flush=True)
        for _ in range(100):
            obs, reward, done, _ = env.step(torch.zeros((env.num_envs, 12), device=env.device))
            if not torch.isfinite(obs).all() or not torch.isfinite(reward).all():
                raise FloatingPointError("Non-finite G1 state or reward")
        if variable:
            env.set_curriculum_stage(2)
            env.v7_command_mix = 1.0
            all_envs = torch.arange(env.num_envs, device=env.device)
            env.command_generator.reset(all_envs)
            command = env.command_generator.command
            bounds = command.new_tensor(cfg.g1_v7_settings["ranges"])
            if not ((command >= bounds[:, 0]) & (command <= bounds[:, 1])).all():
                raise AssertionError("v7 sampled outside the command interval")
            if env.num_envs >= 32 and (command[:, 1:].abs().sum(dim=0) == 0).any():
                if (bounds[1:, 0] != bounds[1:, 1]).all():
                    raise AssertionError("v7 failed to produce lateral and turning commands")
            if "mid_speed_range" in cfg.g1_v7_settings and env.num_envs >= 16:
                group = (all_envs // 2) % 8
                generator = env.command_generator
                direct = (group >= 1) & (group <= 3)
                switch = group == 4
                lo, hi = cfg.g1_v7_settings["mid_speed_range"]
                torch.testing.assert_close(command[switch], env._anchor_command.expand_as(command[switch]))
                assert (generator.time_left[switch] == cfg.g1_v7_settings["lead_in_s"]).all()
                generator._resample(all_envs[switch])
                for mask in (direct, switch):
                    assert ((command[mask, 0] >= lo) & (command[mask, 0] <= hi)).all()
                    assert (command[mask, 1:] == 0).all()
                    assert (generator.time_left[mask] == cfg.g1_v7_settings["long_episode_s"]).all()
                examples = command.new_tensor([[0.35, 0, 0], [0.5, 0, 0], [0.1, 0, 0], [0, 0, 0],
                                               [-0.1, 0, 0], [0, 0.1, 0], [0.35, 0, 0.15]])
                command[:len(examples)] = examples
                env.step(torch.zeros((env.num_envs, 12), device=env.device))
                assert env.reward_features["amp_command_mask"][:len(examples)].tolist() == [
                    True, True, True, False, False, False, False]
                print("[PASS] Mid-speed direct starts, anchor-to-mid transitions, long holds and applied AMP masks.", flush=True)
            if env._push_enabled:
                env._push_at.zero_()
                env.step(torch.zeros((env.num_envs, 12), device=env.device))
                if not (env._push_world.norm(dim=1) > 0).all() or not env.robot.has_external_wrench:
                    raise AssertionError("v7 push pulse did not activate")
                for _ in range(round(cfg.g1_v7_settings["push_duration_s"] / env.step_dt)):
                    env.step(torch.zeros((env.num_envs, 12), device=env.device))
                if env.robot.has_external_wrench:
                    raise AssertionError("v7 push pulse did not clear after its configured duration")
        amp = env.get_amp_obs_for_expert_trans()
        if not torch.isfinite(amp).all():
            raise FloatingPointError("Non-finite AMP observation")
        before_reset = amp[0].clone()
        env.reset(torch.tensor([0], device=env.device))
        torch.testing.assert_close(env.terminal_amp_states[0], before_reset)
        env.episode_length_buf[:] = int(env.max_episode_length) - 1
        _, _, forced_done, forced_info = env.step(torch.zeros((env.num_envs, 12), device=env.device))
        if not forced_info["time_outs"].all():
            raise AssertionError("Forced timeout did not reach all environments")
        stored = []
        old_logs = []
        for _ in range(4):
            _, _, done, info = env.step(torch.zeros((env.num_envs, 12), device=env.device))
            torch.testing.assert_close(info["time_outs"], env.time_out_buf & done)
            if (info["time_outs"] & ~done).any():
                raise AssertionError("Stale timeout on a continuing transition")
            if info["time_outs"].any():
                raise AssertionError("Timeout should have cleared immediately after reset")
            old_logs.append(info["log"])
            stored.append({k: v.clone() for k, v in info["log"].items() if isinstance(v, torch.Tensor)})
        if len({id(log) for log in old_logs}) != len(old_logs):
            raise AssertionError("Logs alias across transitions")
        for log, values in zip(old_logs, stored):
            for key, value in values.items():
                torch.testing.assert_close(log[key], value)
        report = {"physical_joints": env.robot.joint_names,
                  "actor_dim": obs.shape[1], "critic_dim": 1070, "action_dim": 12,
                  "amp_dim": amp.shape[1], "steps": 100, "foot_fk_error_m": fk_error,
                  "terminal_amp_cache": "pass", "timeouts_clear_after_reset": "pass",
                  "logs_independent": "pass", "profile": args.profile,
                  "mean_height_m": env.robot.data.root_pos_w[:, 2].mean().item()}
        (ASSETS / "interface_smoke.json").write_text(json.dumps(report, indent=2))
        print("[PASS] " + json.dumps(report), flush=True)
        return

    log_root = ROOT / "logs/g1_guard_walk"
    if args.mode == "train":
        log_dir = log_root / f"{datetime.now():%Y-%m-%d_%H-%M-%S}_{args.run_name}"
        log_dir.mkdir(parents=True, exist_ok=True)
        dump_yaml(str(log_dir / "params/env.yaml"), cfg)
        dump_yaml(str(log_dir / "params/agent.yaml"), agent)
        (log_dir / "params/curriculum_config.json").write_text(json.dumps(cfg.g1_curriculum_config, indent=2))
        audit_name = "environment_audit.json" if variable else "no_perturbations.json"
        (log_dir / "params" / audit_name).write_text(json.dumps(perturbation_audit, indent=2))
        if variable:
            (log_dir / f"params/{args.profile}_settings.json").write_text(json.dumps(cfg.g1_v7_settings, indent=2))
        (log_dir / "training_origin.json").write_text(json.dumps({
            "origin": "resume" if args.resume else "scratch",
            "resume_checkpoint": str(args.resume) if args.resume else None,
            "actor_initialization_checkpoint": None,
            "requested_iterations": args.max_iterations, "seed": args.seed,
            "profile": args.profile, "no_perturbations": cfg.g1_no_perturbations,
            "reward_revision": cfg.g1_reward_revision,
            "checkpoint_retention": args.keep_checkpoints,
            "curriculum": cfg.g1_curriculum_config,
        }, indent=2))
        layout = {
            "robot": "unitree_g1_29dof", "physical_joint_names": env.robot.joint_names,
            "leg_action_joint_names": [env.robot.joint_names[i] for i in env.guard_leg_ids],
            "guard_arm_pose_rad": GUARD_POSE,
            "fixed_joint_names": [env.robot.joint_names[i] for i in env.fixed_joint_ids],
            "actor_observations": 1020, "critic_observations": 1070,
            "amp_layout": "zero8, q_right6, q_left6, zero8, dq_right6, dq_left6, zero6, feet_left3, feet_right3",
        }
        (log_dir / "control_layout.json").write_text(json.dumps(layout, indent=2))
        # Copy the exact expert used by this run for reproducibility.
        import shutil
        shutil.copy2(agent.amp_motion_files[0], log_dir / "params" / Path(agent.amp_motion_files[0]).name)
        reference_report = "mat_reference_report.json" if args.profile in MAT_PROFILES else "contact_reference_report.json"
        shutil.copy2(ASSETS / reference_report, log_dir / "params" / reference_report)
        source_dir = log_dir / "source"
        source_dir.mkdir()
        for source_file in Path(__file__).parent.glob("g1_*.py"):
            shutil.copy2(source_file, source_dir / source_file.name)
        shutil.copy2(Path(__file__).with_name("run_g1_guard.sh"), source_dir / "run_g1_guard.sh")
        shutil.copy2(ASSETS / "asset_manifest.json", log_dir / "params/asset_manifest.json")
        runner = G1AmpRunner(env, agent.to_dict(), log_dir=str(log_dir), device=agent.device)
        if args.resume:
            restore(runner, args.resume, optimizer=True)
        print(f"[INFO] New G1 training run: {log_dir}", flush=True)
        runner.learn(num_learning_iterations=args.max_iterations, init_at_random_ep_len=False)
        if runner.writer is not None:
            runner.writer.flush()
            runner.writer.close()
    else:
        # Validate the supported baseline configuration before evaluating.
        import yaml
        saved_cfg = yaml.load((checkpoint.parent / "params/env.yaml").read_text(), Loader=yaml.BaseLoader)
        # Reject accidental evaluation with a different training config.
        if {k: float(v) for k, v in saved_cfg["scene"]["robot"]["init_state"]["joint_pos"].items()} != cfg.scene.robot.init_state.joint_pos:
            raise ValueError("Saved guard pose differs; use the matching configuration")
        runner = G1AmpRunner(env, agent.to_dict(), log_dir=None, device=agent.device)
        restore(runner, checkpoint, optimizer=False)
        policy = runner.get_inference_policy(device=env.device)
        steps = 0
        samples = []
        previous_action = torch.zeros((env.num_envs, 12), device=env.device)
        resets = 0
        fall_resets = 0
        timeout_resets = 0
        previous_x = env.robot.data.root_pos_w[:, 0].clone()
        cumulative_dx = torch.zeros_like(previous_x)
        while simulation_app.is_running() and (args.duration == 0 or steps * env.step_dt < args.duration):
            with torch.inference_mode():
                action = policy(obs)
                obs, _, done, infos = env.step(action)
                if args.report:
                    current_x = env.robot.data.root_pos_w[:, 0]
                    cumulative_dx += torch.where(done, 0.0, current_x - previous_x)
                    previous_x = current_x.clone()
                    samples.append({
                        "vx_m_s": infos["log"]["G1/yaw_forward_velocity"].item(),
                        "body_vx_m_s": env.robot.data.root_lin_vel_b[:, 0].mean().item(),
                        "window_vx_m_s": infos["log"]["G1/window_forward_velocity"].item(),
                        "effective_touchdown_fraction": infos["log"]["G1/effective_touchdown_fraction"].item(),
                        "effective_touchdown_rate": infos["log"]["G1/effective_touchdown_rate"].item(),
                        "alternating_touchdown_rate": infos["log"]["G1/alternating_touchdown_rate"].item(),
                        "phase_load_transfer": infos["log"]["G1/phase_load_transfer"].item(),
                        "double_support_fraction": infos["log"]["G1/double_support_fraction"].item(),
                        "stationary_fraction": (env.robot.data.root_lin_vel_b[:, 0].abs() < 0.1).float().mean().item(),
                        "leg_speed_rms_rad_s": env.robot.data.joint_vel[:, env.guard_leg_ids].square().mean().sqrt().item(),
                        "raw_target_delta_rms_rad": cfg.robot.action_scale * (action - previous_action).square().mean().sqrt().item(),
                        "filtered_target_delta_rms_rad": infos["log"]["G1/target_delta_rms_rad"].item(),
                        "height_m": env.robot.data.root_pos_w[:, 2].mean().item(),
                    })
                    previous_action = action.clone()
                    resets += done.sum().item()
                    timed_out = done & infos.get("time_outs", torch.zeros_like(done)).bool()
                    timeout_resets += timed_out.sum().item()
                    fall_resets += (done & ~timed_out).sum().item()
            steps += 1
        if args.report and samples:
            settled = samples[min(100, len(samples) // 2):]
            report = {
                "checkpoint": str(checkpoint), "profile": args.profile,
                "curriculum_stage": runner.curriculum.stage, "amp_mix": runner.curriculum.amp_mix,
                "duration_s": steps * env.step_dt, "num_envs": env.num_envs, "resets": resets,
                "fall_resets": fall_resets, "timeout_resets": timeout_resets,
                "mean_forward_displacement_m": cumulative_dx.mean().item(),
                "settled_means": {key: sum(s[key] for s in settled) / len(settled) for key in settled[0]},
            }
            args.report.parent.mkdir(parents=True, exist_ok=True)
            args.report.write_text(json.dumps(report, indent=2))
            print("[EVALUATION] " + json.dumps(report), flush=True)


if __name__ == "__main__":
    try:
        with ExitStack() as resources:
            main(resources)
    except KeyboardInterrupt:
        pass
    finally:
        print("[INFO] Closing G1 simulation.", flush=True)
        from isaaclab.sim import SimulationContext
        context = SimulationContext.instance()
        if context is not None:
            # Unsubscribe Lab's STOP callback, which otherwise keeps rendering
            # while the timeline is stopped in this server's standalone setup.
            SimulationContext.clear_instance()
            context.stop()
        print("[INFO] G1 timeline stopped.", flush=True)
        simulation_app.close(wait_for_replicator=False)
