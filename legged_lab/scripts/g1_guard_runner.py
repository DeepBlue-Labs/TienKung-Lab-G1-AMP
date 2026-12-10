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

"""Corrected G1-only AMP runner; shared TienKung/RSL code is untouched."""

import copy
import json
import os
import time
from collections import deque
from pathlib import Path

import torch
from g1_guard_commands import VARIABLE_COMMAND_PROFILES
import rsl_rl
from rsl_rl.modules import ActorCritic, Discriminator
from rsl_rl.runners import AmpOnPolicyRunner
from rsl_rl.utils import Normalizer, store_code_state
from g1_guard_amp import G1AMPPPO, G1AMPLoader
from g1_guard_common import load_checkpoint
from g1_guard_curriculum import G1Curriculum, STAGE_NAMES, COST_SCALES


def prune_checkpoints(directory, keep):
    """Keep only the newest numbered checkpoints after a successful save."""
    if type(keep) is not int or keep < 1:
        raise ValueError("Checkpoint retention must be a positive integer")
    files = [p for p in Path(directory).glob("model_*.pt") if p.stem[6:].isdigit()]
    files.sort(key=lambda p: int(p.stem[6:]))
    for path in files[:-keep]:
        path.unlink()


def mix_amp_reward(discriminator, amp_obs, next_amp_obs, task_rewards, normalizer, amp_mix):
    """Off means unchanged task rewards; never accidentally AMP-only lerp=0."""
    if not 0 <= amp_mix <= 0.1:
        raise ValueError("Invalid AMP mixture")
    if amp_mix == 0.0:
        return task_rewards
    discriminator.task_reward_lerp = 1.0 - amp_mix
    return discriminator.predict_amp_reward(
        amp_obs, next_amp_obs, task_rewards, normalizer=normalizer)[0]


def snapshot_log(log, episode_count=0):
    result = {key: value.detach().clone() if isinstance(value, torch.Tensor) else value
              for key, value in log.items()}
    result["_episode_count"] = episode_count
    return result


def aggregate_logs(records, device):
    """Union keys; average step metrics and weight episode summaries by resets."""
    result = {}
    keys = sorted({key for record in records for key in record if not key.startswith("_")})
    for key in keys:
        values, weights = [], []
        episode_metric = key.startswith(("Episode/", "Episode_Reward/"))
        for record in records:
            if key not in record:
                continue
            weight = record.get("_episode_count", 0) if episode_metric else 1
            if weight <= 0:
                continue
            values.append(torch.as_tensor(record[key], device=device).float().mean())
            weights.append(weight)
        if values:
            w = torch.as_tensor(weights, device=device, dtype=torch.float32)
            result[key] = (torch.stack(values) * w).sum() / w.sum()
    return result


class G1AmpRunner(AmpOnPolicyRunner):
    def __init__(self, env, train_cfg, log_dir=None, device="cpu"):
        self.cfg = copy.deepcopy(train_cfg)
        self.alg_cfg = copy.deepcopy(train_cfg["algorithm"])
        self.policy_cfg = copy.deepcopy(train_cfg["policy"])
        self.device, self.env = device, env
        self._configure_multi_gpu()
        if self.is_distributed:
            raise ValueError("This G1 baseline is validated for one GPU")
        if self.policy_cfg.pop("class_name") != "ActorCritic":
            raise ValueError("G1 v5 requires the supported feed-forward ActorCritic")
        if self.alg_cfg.pop("class_name") != "G1AMPPPO":
            raise ValueError("G1 v5 must use the corrected G1AMPPPO")
        if self.cfg.get("empirical_normalization", False):
            raise ValueError("G1 actor export expects unnormalized policy observations")
        if self.alg_cfg.get("rnd_cfg") or self.alg_cfg.get("symmetry_cfg"):
            raise ValueError("RND/symmetry are not enabled in this G1 baseline")
        self.training_type, self.privileged_obs_type = "rl", "critic"
        obs, extras = env.get_observations()
        num_obs = obs.shape[1]
        num_critic = extras["observations"]["critic"].shape[1]
        policy = ActorCritic(num_obs, num_critic, env.num_actions, **self.policy_cfg).to(device)
        amp_data = G1AMPLoader(
            device, time_between_frames=env.step_dt, preload_transitions=True,
            num_preload_transitions=train_cfg["amp_num_preload_transitions"],
            motion_files=train_cfg["amp_motion_files"])
        normalizer = Normalizer(amp_data.observation_dim)
        discriminator = Discriminator(
            amp_data.observation_dim * 2, train_cfg["amp_reward_coef"],
            train_cfg["amp_discr_hidden_dims"], device, train_cfg["amp_task_reward_lerp"]).to(device)
        minimum_std = torch.as_tensor(train_cfg["min_normalized_std"], device=device, dtype=torch.float32)
        self.alg = G1AMPPPO(policy, discriminator, amp_data, normalizer,
                           device=device, min_std=minimum_std,
                           multi_gpu_cfg=self.multi_gpu_cfg, **self.alg_cfg)
        self.num_steps_per_env = int(train_cfg["num_steps_per_env"])
        self.save_interval = int(train_cfg["save_interval"])
        self.empirical_normalization = False
        self.obs_normalizer = torch.nn.Identity().to(device)
        self.privileged_obs_normalizer = torch.nn.Identity().to(device)
        self.alg.init_storage("rl", env.num_envs, self.num_steps_per_env,
                              [num_obs], [num_critic], [env.num_actions])
        self.disable_logs = False
        self.log_dir, self.writer, self.logger_type = log_dir, None, "tensorboard"
        self.tot_timesteps, self.tot_time, self.current_learning_iteration = 0, 0, 0
        self.git_status_repos = [rsl_rl.__file__, __file__]
        self.keep_checkpoints = int(train_cfg["g1_keep_checkpoints"])
        if self.keep_checkpoints < 1:
            raise ValueError("At least one checkpoint must be retained")
        self.curriculum = G1Curriculum(env.cfg.g1_curriculum_config)
        staged_costs = ("energy", "dof_acc_l2", "action_rate_l2", "ankle_torque", "leg_velocity_l2",
                        "body_orientation_l2", "torso_roll_pitch_rate_l2", "torso_lateral_velocity_l2")
        self._base_cost_weights = {
            name: float(term.weight) for name in staged_costs
            if (term := getattr(env.cfg.reward, name, None)) is not None and term.weight != 0.0
        }
        self.apply_curriculum()

    def apply_curriculum(self):
        self.env.set_curriculum_stage(self.curriculum.stage)
        if getattr(self.env.cfg, "g1_profile", None) in VARIABLE_COMMAND_PROFILES:
            ramp = self.env.cfg.g1_v7_settings["mix_ramp_updates"]
            self.env.v7_command_mix = 0.20 + 0.80 * min(1.0, self.curriculum.stage_updates / ramp)
        self.env.curriculum_weights = self.curriculum.weights
        scale = COST_SCALES[self.curriculum.stage]
        for name, base in self._base_cost_weights.items():
            term = copy.deepcopy(self.env.reward_manager.get_term_cfg(name))
            term.weight = base * scale
            self.env.reward_manager.set_term_cfg(name, term)
        term = copy.deepcopy(self.env.reward_manager.get_term_cfg("termination_penalty"))
        term.weight = self.curriculum.termination_weight
        self.env.reward_manager.set_term_cfg("termination_penalty", term)
        self.alg.discriminator.task_reward_lerp = 1.0 - self.curriculum.amp_mix

    def log(self, locs, width=80, pad=35):
        # The original logger only considers the first record's keys. Supply
        # one correctly aggregated dictionary instead of mutable step aliases.
        locs = dict(locs)
        combined = aggregate_logs(locs["ep_infos"], self.device)
        locs["ep_infos"] = [combined] if combined else []
        super().log(locs, width=width, pad=pad)

    def save(self, path, infos=None):
        details = {"g1_algorithm_revision": self.env.cfg.g1_algorithm_revision,
                   "g1_reward_revision": self.env.cfg.g1_reward_revision,
                   "curriculum": self.curriculum.state_dict(),
                   "min_std": self.alg.min_std.detach().cpu().tolist()}
        if infos is not None:
            details["extra"] = infos
        path = Path(path)
        temporary = path.with_suffix(".pt.partial")
        super().save(str(temporary), infos=details)
        os.replace(temporary, path)
        prune_checkpoints(path.parent, self.keep_checkpoints)
        state_path = path.parent / "curriculum_state.json"
        temporary_state = state_path.with_suffix(".json.partial")
        temporary_state.write_text(json.dumps(details["curriculum"], indent=2))
        os.replace(temporary_state, state_path)

    def load(self, path, load_optimizer=True):
        saved = load_checkpoint(path, self.device)
        details = saved.get("infos") or {}
        if details.get("g1_algorithm_revision") != self.env.cfg.g1_algorithm_revision:
            raise ValueError("Checkpoint algorithm differs from the current G1 algorithm")
        if details.get("g1_reward_revision") != self.env.cfg.g1_reward_revision:
            raise ValueError("Checkpoint reward differs from the selected G1 profile")
        self.curriculum.load_state_dict(details.get("curriculum") or {})
        for key in ("model_state_dict", "discriminator_state_dict"):
            if not all(torch.isfinite(value).all() for value in saved[key].values()):
                raise ValueError(f"Non-finite checkpoint tensors in {key}")
        self.alg.policy.load_state_dict(saved["model_state_dict"], strict=True)
        self.alg.discriminator.load_state_dict(saved["discriminator_state_dict"], strict=True)
        self.alg.amp_normalizer = saved["amp_normalizer"]
        self.alg.clamp_std()
        if load_optimizer:
            self.alg.optimizer.load_state_dict(saved["optimizer_state_dict"])
            self.alg.learning_rate = float(self.alg.optimizer.param_groups[0]["lr"])
            self.current_learning_iteration = int(saved["iter"]) + 1
        self.apply_curriculum()
        print(f"[INFO] Restored curriculum: {STAGE_NAMES[self.curriculum.stage]}, AMP mix={self.curriculum.amp_mix:.4f}", flush=True)
        return details

    def learn(self, num_learning_iterations, init_at_random_ep_len=False):
        if init_at_random_ep_len:
            raise ValueError("Use fixed initial episode counters in this no-perturbation baseline")
        if self.log_dir is not None and self.writer is None:
            from torch.utils.tensorboard import SummaryWriter
            self.writer = SummaryWriter(log_dir=self.log_dir, flush_secs=10)
        obs, extras = self.env.get_observations()
        privileged_obs = extras["observations"]["critic"]
        amp_obs = self.env.get_amp_obs_for_expert_trans()
        self.train_mode()
        rewbuffer, lenbuffer = deque(maxlen=100), deque(maxlen=100)
        cur_reward_sum = torch.zeros(self.env.num_envs, device=self.device)
        cur_episode_length = torch.zeros_like(cur_reward_sum)
        start_iter = self.current_learning_iteration
        tot_iter = start_iter + num_learning_iterations
        for it in range(start_iter, tot_iter):
            ep_infos = []
            start = time.perf_counter()
            with torch.inference_mode():
                for _ in range(self.num_steps_per_env):
                    actions = self.alg.act(obs, privileged_obs, amp_obs)
                    obs, task_rewards, dones, infos = self.env.step(actions)
                    next_amp_obs = self.env.get_amp_obs_for_expert_trans()
                    transition_next = next_amp_obs.clone()
                    ids = self.env.reset_env_ids
                    transition_next[ids] = self.env.terminal_amp_states[ids]
                    rewards = mix_amp_reward(
                        self.alg.discriminator, amp_obs, transition_next, task_rewards,
                        self.alg.amp_normalizer, self.curriculum.amp_mix)
                    if self.curriculum.amp_mix and getattr(self.env.cfg, "g1_profile", None) in VARIABLE_COMMAND_PROFILES:
                        rewards = torch.where(self.env.reward_features["amp_command_mask"], rewards, task_rewards)
                    self.alg.process_env_step(rewards, dones, infos, transition_next)
                    amp_obs = next_amp_obs.clone()
                    privileged_obs = infos["observations"]["critic"]
                    if "G1/mid_speed_time_fraction" in infos["log"]:
                        infos["log"]["G1/mid_speed_mean_amp_weight_all_envs"] = (
                            infos["log"]["G1/mid_speed_time_fraction"] * self.curriculum.amp_mix)
                    ep_infos.append(snapshot_log(infos.get("log", {}), len(ids)))
                    cur_reward_sum += rewards
                    cur_episode_length += 1
                    if len(ids):
                        rewbuffer.extend(cur_reward_sum[ids].cpu().tolist())
                        lenbuffer.extend(cur_episode_length[ids].cpu().tolist())
                        cur_reward_sum[ids] = 0.0
                        cur_episode_length[ids] = 0.0
                collection_time = time.perf_counter() - start
                start = time.perf_counter()
                self.alg.compute_returns(privileged_obs)
            loss_dict = self.alg.update()
            learn_time = time.perf_counter() - start
            self.current_learning_iteration = it
            combined = aggregate_logs(ep_infos, self.device)
            step_metric = ("G1/effective_touchdown_rate" if self.curriculum.load_transfer
                           and self.curriculum.stage > 0 else "G1/alternating_touchdown_rate")
            velocity_metric = "G1/window_forward_velocity"
            if getattr(self.env.cfg, "g1_profile", None) in VARIABLE_COMMAND_PROFILES and self.curriculum.stage == 2:
                step_metric = "G1/anchor_step_rate"
                velocity_metric = "G1/anchor_forward_velocity"
            metrics = {"phase_support": combined["G1/phase_support_score"].item(),
                       "alternating_rate": combined[step_metric].item(),
                       "velocity": combined[velocity_metric].item(),
                       "upright": combined["G1/upright_fraction"].item(),
                       "fall_rate": combined["G1/current_fall_fraction"].item() / self.env.step_dt}
            promoted = self.curriculum.observe(metrics)
            self.apply_curriculum()
            if promoted:
                print(f"[CURRICULUM] iteration {it}: {STAGE_NAMES[self.curriculum.stage]} (measured skills passed)", flush=True)
            if self.writer is not None:
                self.writer.add_scalar("G1/actor_updates_enabled", 1.0, it)
                self.writer.add_scalar("G1/min_action_std", self.alg.policy.action_std.min().item(), it)
                self.writer.add_scalar("Curriculum/next_stage", self.curriculum.stage, it)
                self.writer.add_scalar("Curriculum/amp_mix", self.curriculum.amp_mix, it)
                self.writer.add_scalar("Curriculum/falls_per_env_second", metrics["fall_rate"], it)
                self.log(locals())
                if it % self.save_interval == 0:
                    self.save(os.path.join(self.log_dir, f"model_{it}.pt"))
            if it == start_iter and self.log_dir is not None:
                store_code_state(self.log_dir, self.git_status_repos)
        if self.log_dir is not None:
            self.save(os.path.join(self.log_dir, f"model_{self.current_learning_iteration}.pt"))
            self.writer.flush()
