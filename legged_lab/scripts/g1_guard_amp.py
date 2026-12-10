# Copyright (c) 2021-2024, The RSL-RL Project Developers.
# Copyright (c) 2022-2025, The Isaac Lab Project Developers.
# Copyright (c) 2025-2026, The Legged Lab and TienKung-Lab Project Developers.
# All rights reserved. Modifications are licensed under BSD-3-Clause.
#
# G1-only fixes. The update method below is derived from the bundled AMPPPO;
# the shared RSL-RL implementation and original TienKung task are unchanged.
"""Correct AMP statistics, common discriminator input scale, and exploration floor."""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn

from rsl_rl.algorithms.amp_ppo import AMPPPO
from rsl_rl.utils.motion_loader import AMPLoader


class _RawMoments:
    """Accumulate raw AMP moments on device, transferring only 2 x features once.

    This accumulator is ephemeral. Checkpoints keep the original RSL Normalizer
    class and its NumPy moments, so no additional pickle allowlist is required.
    """

    def __init__(self):
        self.count = 0
        self.mean = None
        self.m2 = None

    @torch.no_grad()
    def add(self, data):
        count = data.shape[0]
        if not count:
            return
        var, mean = torch.var_mean(data.detach(), dim=0, unbiased=False)
        # Only feature-size moments need float64; avoid a full float64 batch.
        mean, var = mean.double(), var.double()
        if self.count == 0:
            self.count, self.mean, self.m2 = count, mean, var * count
            return
        total = self.count + count
        delta = mean - self.mean
        self.m2 = self.m2 + var * count + delta.square() * self.count * count / total
        self.mean = self.mean + delta * count / total
        self.count = total

    @torch.no_grad()
    def update(self, normalizer):
        if self.count:
            moments = torch.stack((self.mean, self.m2 / self.count)).cpu().numpy()
            normalizer.update_from_moments(moments[0], moments[1], self.count)


class G1AMPPPO(AMPPPO):
    """G1 implementation using raw AMP statistics and a real std floor.

    Pass the actual ``min_normalized_std`` tensor as ``min_std``; zero-filled
    placeholders are rejected. Statistics stay fixed during one PPO update and
    are merged once afterwards from both ends of policy AND expert transitions.
    """

    def __init__(self, *args, min_std=None, **kwargs):
        super().__init__(*args, min_std=min_std, **kwargs)
        parameter = getattr(self.policy, "std", None)
        if parameter is None:
            parameter = getattr(self.policy, "log_std", None)
        if parameter is None:
            raise TypeError("G1 exploration floor requires policy.std or policy.log_std")
        if min_std is None:
            raise ValueError("Pass the configured min_normalized_std values to G1AMPPPO")
        floor = torch.as_tensor(min_std, dtype=parameter.dtype, device=parameter.device)
        if floor.numel() == 1:
            floor = floor.expand_as(parameter)
        elif floor.shape != parameter.shape:
            raise ValueError(f"std floor shape {tuple(floor.shape)} != {tuple(parameter.shape)}")
        if not bool(torch.isfinite(floor).all()) or not bool((floor > 0).all()):
            raise ValueError("G1 minimum exploration std must be finite and strictly positive")
        self.min_std = floor.detach().clone()
        self.clamp_std()

    @torch.no_grad()
    def clamp_std(self):
        """Enforce the configured floor after initialization, restore, and steps."""
        parameter = getattr(self.policy, "std", None)
        if parameter is not None:
            parameter.copy_(torch.maximum(parameter, self.min_std))
        else:
            parameter = self.policy.log_std
            parameter.copy_(torch.maximum(parameter, torch.log(self.min_std)))

    def act(self, obs, critic_obs, amp_obs):
        # This also protects a policy loaded by a runner before its first action.
        self.clamp_std()
        return super().act(obs, critic_obs, amp_obs)

    def process_env_step(self, rewards, dones, infos, amp_obs):
        if "time_outs" in infos:
            # A stale timeout on a continuing transition must never bootstrap.
            # Mask without a per-step CUDA -> CPU assertion/synchronization.
            infos = dict(infos)
            timeout = torch.as_tensor(infos["time_outs"], device=dones.device)
            if timeout.numel() != dones.numel():
                raise ValueError("time_outs and dones must have the same number of environments")
            infos["time_outs"] = (timeout.reshape_as(dones).bool() & dones.bool()).clone()
        return super().process_env_step(rewards, dones, infos, amp_obs)


    def update(self):  # noqa: C901
        # Apart from the marked G1 blocks this matches bundled AMPPPO.update.
        self.clamp_std()
        raw_moments = _RawMoments()
        if self.amp_normalizer is not None:
            # Freeze one feature scale throughout classification and GP in this
            # optimization pass. CPU moments are copied only once, not 4/batch.
            norm_mean = torch.as_tensor(self.amp_normalizer.mean, device=self.device, dtype=torch.float32)
            norm_std = torch.sqrt(torch.as_tensor(
                self.amp_normalizer.var + self.amp_normalizer.epsilon,
                device=self.device, dtype=torch.float32))
            norm_clip = self.amp_normalizer.clip_obs
        mean_value_loss = 0
        mean_surrogate_loss = 0
        mean_entropy = 0
        mean_amp_loss = 0
        mean_grad_pen_loss = 0
        mean_policy_pred = 0
        mean_expert_pred = 0
        # -- RND loss
        if self.rnd:
            mean_rnd_loss = 0
        else:
            mean_rnd_loss = None
        # -- Symmetry loss
        if self.symmetry:
            mean_symmetry_loss = 0
        else:
            mean_symmetry_loss = None

        # generator for mini batches
        if self.policy.is_recurrent:
            generator = self.storage.recurrent_mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)
        else:
            generator = self.storage.mini_batch_generator(self.num_mini_batches, self.num_learning_epochs)

        amp_policy_generator = self.amp_storage.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches,
        )
        amp_expert_generator = self.amp_data.feed_forward_generator(
            self.num_learning_epochs * self.num_mini_batches,
            self.storage.num_envs * self.storage.num_transitions_per_env // self.num_mini_batches,
        )

        # iterate over batches
        for sample, sample_amp_policy, sample_amp_expert in zip(generator, amp_policy_generator, amp_expert_generator):
            (
                obs_batch,
                critic_obs_batch,
                actions_batch,
                target_values_batch,
                advantages_batch,
                returns_batch,
                old_actions_log_prob_batch,
                old_mu_batch,
                old_sigma_batch,
                hid_states_batch,
                masks_batch,
                rnd_state_batch,
            ) = sample

            # number of augmentations per sample
            # we start with 1 and increase it if we use symmetry augmentation
            num_aug = 1
            # original batch size
            original_batch_size = obs_batch.shape[0]

            # check if we should normalize advantages per mini batch
            if self.normalize_advantage_per_mini_batch:
                with torch.no_grad():
                    advantages_batch = (advantages_batch - advantages_batch.mean()) / (advantages_batch.std() + 1e-8)

            # Perform symmetric augmentation
            if self.symmetry and self.symmetry["use_data_augmentation"]:
                # augmentation using symmetry
                data_augmentation_func = self.symmetry["data_augmentation_func"]
                # returned shape: [batch_size * num_aug, ...]
                obs_batch, actions_batch = data_augmentation_func(
                    obs=obs_batch, actions=actions_batch, env=self.symmetry["_env"], obs_type="policy"
                )
                critic_obs_batch, _ = data_augmentation_func(
                    obs=critic_obs_batch, actions=None, env=self.symmetry["_env"], obs_type="critic"
                )
                # compute number of augmentations per sample
                num_aug = int(obs_batch.shape[0] / original_batch_size)
                # repeat the rest of the batch
                # -- actor
                old_actions_log_prob_batch = old_actions_log_prob_batch.repeat(num_aug, 1)
                # -- critic
                target_values_batch = target_values_batch.repeat(num_aug, 1)
                advantages_batch = advantages_batch.repeat(num_aug, 1)
                returns_batch = returns_batch.repeat(num_aug, 1)

            # Recompute actions log prob and entropy for current batch of transitions
            # Note: we need to do this because we updated the policy with the new parameters
            # -- actor
            self.policy.act(obs_batch, masks=masks_batch, hidden_states=hid_states_batch[0])
            actions_log_prob_batch = self.policy.get_actions_log_prob(actions_batch)
            # -- critic
            value_batch = self.policy.evaluate(critic_obs_batch, masks=masks_batch, hidden_states=hid_states_batch[1])
            # -- entropy
            # we only keep the entropy of the first augmentation (the original one)
            mu_batch = self.policy.action_mean[:original_batch_size]
            sigma_batch = self.policy.action_std[:original_batch_size]
            entropy_batch = self.policy.entropy[:original_batch_size]

            # KL
            if self.desired_kl is not None and self.schedule == "adaptive":
                with torch.inference_mode():
                    kl = torch.sum(
                        torch.log(sigma_batch / old_sigma_batch + 1.0e-5)
                        + (torch.square(old_sigma_batch) + torch.square(old_mu_batch - mu_batch))
                        / (2.0 * torch.square(sigma_batch))
                        - 0.5,
                        axis=-1,
                    )
                    kl_mean = torch.mean(kl)

                    # Reduce the KL divergence across all GPUs
                    if self.is_multi_gpu:
                        torch.distributed.all_reduce(kl_mean, op=torch.distributed.ReduceOp.SUM)
                        kl_mean /= self.gpu_world_size

                    # Update the learning rate
                    # Perform this adaptation only on the main process
                    # TODO: Is this needed? If KL-divergence is the "same" across all GPUs,
                    #       then the learning rate should be the same across all GPUs.
                    if self.gpu_global_rank == 0:
                        if kl_mean > self.desired_kl * 2.0:
                            self.learning_rate = max(1e-5, self.learning_rate / 1.5)
                        elif kl_mean < self.desired_kl / 2.0 and kl_mean > 0.0:
                            self.learning_rate = min(1e-2, self.learning_rate * 1.5)

                    # Update the learning rate for all GPUs
                    if self.is_multi_gpu:
                        lr_tensor = torch.tensor(self.learning_rate, device=self.device)
                        torch.distributed.broadcast(lr_tensor, src=0)
                        self.learning_rate = lr_tensor.item()

                    # Update the learning rate for all parameter groups
                    for param_group in self.optimizer.param_groups:
                        param_group["lr"] = self.learning_rate

            # Surrogate loss
            ratio = torch.exp(actions_log_prob_batch - torch.squeeze(old_actions_log_prob_batch))
            surrogate = -torch.squeeze(advantages_batch) * ratio
            surrogate_clipped = -torch.squeeze(advantages_batch) * torch.clamp(
                ratio, 1.0 - self.clip_param, 1.0 + self.clip_param
            )
            surrogate_loss = torch.max(surrogate, surrogate_clipped).mean()

            # Value function loss
            if self.use_clipped_value_loss:
                value_clipped = target_values_batch + (value_batch - target_values_batch).clamp(
                    -self.clip_param, self.clip_param
                )
                value_losses = (value_batch - returns_batch).pow(2)
                value_losses_clipped = (value_clipped - returns_batch).pow(2)
                value_loss = torch.max(value_losses, value_losses_clipped).mean()
            else:
                value_loss = (returns_batch - value_batch).pow(2).mean()

            loss = surrogate_loss + self.value_loss_coef * value_loss - self.entropy_coef * entropy_batch.mean()

            # Symmetry loss
            if self.symmetry:
                # obtain the symmetric actions
                # if we did augmentation before then we don't need to augment again
                if not self.symmetry["use_data_augmentation"]:
                    data_augmentation_func = self.symmetry["data_augmentation_func"]
                    obs_batch, _ = data_augmentation_func(
                        obs=obs_batch, actions=None, env=self.symmetry["_env"], obs_type="policy"
                    )
                    # compute number of augmentations per sample
                    num_aug = int(obs_batch.shape[0] / original_batch_size)

                # actions predicted by the actor for symmetrically-augmented observations
                mean_actions_batch = self.policy.act_inference(obs_batch.detach().clone())

                # compute the symmetrically augmented actions
                # note: we are assuming the first augmentation is the original one.
                #   We do not use the action_batch from earlier since that action was sampled from the distribution.
                #   However, the symmetry loss is computed using the mean of the distribution.
                action_mean_orig = mean_actions_batch[:original_batch_size]
                _, actions_mean_symm_batch = data_augmentation_func(
                    obs=None, actions=action_mean_orig, env=self.symmetry["_env"], obs_type="policy"
                )

                # compute the loss (we skip the first augmentation as it is the original one)
                mse_loss = torch.nn.MSELoss()
                symmetry_loss = mse_loss(
                    mean_actions_batch[original_batch_size:], actions_mean_symm_batch.detach()[original_batch_size:]
                )
                # add the loss to the total loss
                if self.symmetry["use_mirror_loss"]:
                    loss += self.symmetry["mirror_loss_coeff"] * symmetry_loss
                else:
                    symmetry_loss = symmetry_loss.detach()

            # Random Network Distillation loss
            if self.rnd:
                # predict the embedding and the target
                predicted_embedding = self.rnd.predictor(rnd_state_batch)
                target_embedding = self.rnd.target(rnd_state_batch).detach()
                # compute the loss as the mean squared error
                mseloss = torch.nn.MSELoss()
                rnd_loss = mseloss(predicted_embedding, target_embedding)

            # Discriminator loss.
            raw_states = (*sample_amp_policy, *sample_amp_expert)
            if self.amp_normalizer is not None:
                with torch.no_grad():
                    for raw_state in raw_states:
                        raw_moments.add(raw_state)
                    states = tuple(torch.clamp((state - norm_mean) / norm_std,
                                               -norm_clip, norm_clip) for state in raw_states)
            else:
                states = raw_states
            policy_state, policy_next_state, expert_state, expert_next_state = states
            policy_d = self.discriminator(torch.cat([policy_state, policy_next_state], dim=-1))
            expert_d = self.discriminator(torch.cat([expert_state, expert_next_state], dim=-1))
            expert_loss = torch.nn.MSELoss()(expert_d, torch.ones(expert_d.size(), device=self.device))
            policy_loss = torch.nn.MSELoss()(policy_d, -1 * torch.ones(policy_d.size(), device=self.device))
            amp_loss = 0.5 * (expert_loss + policy_loss)
            grad_pen_loss = self.discriminator.compute_grad_pen(expert_state, expert_next_state, lambda_=10)
            loss += self.amploss_coef * amp_loss + self.amploss_coef * grad_pen_loss

            # Compute the gradients
            # -- For PPO
            self.optimizer.zero_grad()
            loss.backward()
            # -- For RND
            if self.rnd:
                self.rnd_optimizer.zero_grad()  # type: ignore
                rnd_loss.backward()

            # Collect gradients from all GPUs
            if self.is_multi_gpu:
                self.reduce_parameters()

            # Apply the gradients
            # -- For PPO
            nn.utils.clip_grad_norm_(self.policy.parameters(), self.max_grad_norm)
            self.optimizer.step()
            self.clamp_std()
            # -- For RND
            if self.rnd_optimizer:
                self.rnd_optimizer.step()

            # Store the losses
            mean_value_loss += value_loss.detach()
            mean_surrogate_loss += surrogate_loss.detach()
            mean_entropy += entropy_batch.mean().detach()
            mean_amp_loss += amp_loss.detach()
            mean_grad_pen_loss += grad_pen_loss.detach()
            mean_policy_pred += policy_d.mean().detach()
            mean_expert_pred += expert_d.mean().detach()
            # -- RND loss
            if mean_rnd_loss is not None:
                mean_rnd_loss += rnd_loss.detach()
            # -- Symmetry loss
            if mean_symmetry_loss is not None:
                mean_symmetry_loss += symmetry_loss.detach()

        if self.amp_normalizer is not None:
            raw_moments.update(self.amp_normalizer)

        # -- For PPO
        num_updates = self.num_learning_epochs * self.num_mini_batches
        mean_value_loss /= num_updates
        mean_surrogate_loss /= num_updates
        mean_entropy /= num_updates
        # -- For RND
        if mean_rnd_loss is not None:
            mean_rnd_loss /= num_updates
        # -- For Symmetry
        if mean_symmetry_loss is not None:
            mean_symmetry_loss /= num_updates
        # -- Clear the storage
        mean_amp_loss /= num_updates
        mean_grad_pen_loss /= num_updates
        mean_policy_pred /= num_updates
        mean_expert_pred /= num_updates
        self.storage.clear()

        # construct the loss dictionary
        loss_dict = {
            "value_function": mean_value_loss,
            "surrogate": mean_surrogate_loss,
            "entropy": mean_entropy,
            "amp": mean_amp_loss,
            "amp_grad_pen": mean_grad_pen_loss,
            "amp_policy_pred": mean_policy_pred,
            "amp_expert_pred": mean_expert_pred,
        }
        if self.rnd:
            loss_dict["rnd"] = mean_rnd_loss
        if self.symmetry:
            loss_dict["symmetry"] = mean_symmetry_loss

        # One small transfer for all scalar diagnostics instead of one / batch.
        keys = list(loss_dict)
        scalar_values = torch.stack([loss_dict[key].detach() for key in keys]).cpu().tolist()
        return dict(zip(keys, scalar_values))


class G1AMPLoader(AMPLoader):
    """Use N-1 intervals for N frames, including the repeated cycle endpoint."""

    def traj_time_sample(self, traj_idx):
        # Uniform sampling avoids the parent's point mass at t=0 after clipping.
        available = max(0.0, float(self.trajectory_lens[traj_idx]) - self.time_between_frames)
        return np.random.uniform() * available

    def traj_time_sample_batch(self, traj_idxs):
        available = np.maximum(0.0, self.trajectory_lens[traj_idxs] - self.time_between_frames)
        return np.random.uniform(size=len(traj_idxs)) * available

    def _interpolate_batch(self, trajectories, traj_idxs, times):
        traj_idxs = np.asarray(traj_idxs, dtype=np.int64)
        times = np.asarray(times, dtype=np.float64)
        frame = np.clip(times / self.trajectory_frame_durations[traj_idxs],
                        0.0, self.trajectory_num_frames[traj_idxs] - 1.0)
        low = np.floor(frame).astype(np.int64)
        high = np.minimum(low + 1, self.trajectory_num_frames[traj_idxs].astype(np.int64) - 1)
        result = torch.empty(len(traj_idxs), self.observation_dim,
                             device=self.device, dtype=trajectories[0].dtype)
        for trajectory_index in np.unique(traj_idxs):
            mask = traj_idxs == trajectory_index
            trajectory = trajectories[trajectory_index]
            blend = torch.as_tensor(frame[mask] - low[mask], device=self.device,
                                    dtype=trajectory.dtype).unsqueeze(-1)
            starts = trajectory[torch.as_tensor(low[mask], device=self.device)]
            ends = trajectory[torch.as_tensor(high[mask], device=self.device)]
            result[torch.as_tensor(mask, device=self.device)] = torch.lerp(starts, ends, blend)
        return result

    def get_frame_at_time_batch(self, traj_idxs, times):
        return self._interpolate_batch(self.trajectories, traj_idxs, times)

    def get_full_frame_at_time_batch(self, traj_idxs, times):
        return self._interpolate_batch(self.trajectories_full, traj_idxs, times)

    def get_frame_at_time(self, traj_idx, time):
        return self.get_frame_at_time_batch([traj_idx], [time])[0]

    def get_full_frame_at_time(self, traj_idx, time):
        # Parent's scalar helper drops foot features; G1 must retain all 52.
        return self.get_full_frame_at_time_batch([traj_idx], [time])[0]
