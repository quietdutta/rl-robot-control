"""
PPO training loop.

Orchestrates the standard on-policy RL cycle:

    1. Collect n_steps transitions using the current stochastic policy.
    2. Compute GAE advantage estimates on the rollout.
    3. Perform n_epochs of mini-batch PPO gradient updates.
    4. Discard the rollout buffer and repeat.

Between updates, evaluation episodes are run with the deterministic
(mean) policy on a separate environment instance so that the
normalisation statistics in the training environment are not
contaminated by off-policy exploration.

Checkpoints are saved to ``config.save_dir`` at every evaluation
interval and once more at the end of training.
"""

from __future__ import annotations

import time
from pathlib import Path
from typing import Tuple

import numpy as np
import torch

from agent.ppo import PPOAgent
from agent.buffer import RolloutBuffer
from envs.pendulum_wrapper import NormalizedEnv
from utils.logger import TrainingLogger
from config import PPOConfig


class Trainer:
    """Manages the full PPO training lifecycle.

    Args:
        config:   Hyperparameter configuration.
        agent:    Initialised ``PPOAgent``.
        env:      Training environment (with normalisation enabled).
        eval_env: Separate evaluation environment (reward normalisation
                  should be disabled so that reported rewards are
                  human-interpretable).
        logger:   ``TrainingLogger`` instance.
    """

    def __init__(
        self,
        config: PPOConfig,
        agent: PPOAgent,
        env: NormalizedEnv,
        eval_env: NormalizedEnv,
        logger: TrainingLogger,
    ) -> None:
        self.config   = config
        self.agent    = agent
        self.env      = env
        self.eval_env = eval_env
        self.logger   = logger

        obs_dim    = env.observation_space.shape[0]
        action_dim = env.action_space.shape[0]

        self.buffer = RolloutBuffer(
            n_steps    = config.n_steps,
            obs_dim    = obs_dim,
            action_dim = action_dim,
            gamma      = config.gamma,
            gae_lambda = config.gae_lambda,
            device     = config.device,
        )

        self.global_step    = 0
        self.n_updates      = 0
        self._ep_rewards: list = []
        self._ep_lengths: list = []

    # ── Main training loop ────────────────────────────────────────────────

    def train(self) -> None:
        """Run the training loop until ``config.total_timesteps`` is reached."""
        obs, _ = self.env.reset(seed=self.config.seed)
        ep_reward  = 0.0
        ep_length  = 0
        done       = False
        start_time = time.time()

        print(f"\n{'-'*58}")
        print(f"  Training started  |  device: {self.config.device}")
        print(f"{'-'*58}\n")

        while self.global_step < self.config.total_timesteps:

            # ── 1. Collect rollout ────────────────────────────────────────
            self.buffer.reset()

            for _ in range(self.config.n_steps):
                action, log_prob, value = self.agent.get_action_and_value(obs)

                # Clip to env bounds before stepping; store the raw
                # (unclipped) action so that log-prob consistency holds.
                clipped = np.clip(
                    action,
                    self.env.action_space.low,
                    self.env.action_space.high,
                )
                next_obs, reward, terminated, truncated, _ = self.env.step(clipped)
                done = terminated or truncated

                self.buffer.add(obs, action, reward, done, value, log_prob)
                obs        = next_obs
                ep_reward += reward
                ep_length += 1
                self.global_step += 1

                if done:
                    self._ep_rewards.append(ep_reward)
                    self._ep_lengths.append(ep_length)
                    ep_reward = 0.0
                    ep_length = 0
                    obs, _ = self.env.reset()

                # Console + logger output every log_freq steps.
                if (
                    self.global_step % self.config.log_freq == 0
                    and self._ep_rewards
                ):
                    elapsed      = time.time() - start_time
                    fps          = self.global_step / elapsed
                    mean_reward  = float(np.mean(self._ep_rewards[-20:]))
                    mean_length  = float(np.mean(self._ep_lengths[-20:]))

                    self.logger.log_scalar(
                        "train/mean_episode_reward", mean_reward, self.global_step
                    )
                    self.logger.log_scalar(
                        "train/mean_episode_length", mean_length, self.global_step
                    )
                    self.logger.log_scalar("train/fps", fps, self.global_step)

                    print(
                        f"  step {self.global_step:>8,d}"
                        f"  |  reward {mean_reward:>8.2f}"
                        f"  |  ep_len {mean_length:>5.0f}"
                        f"  |  fps {fps:>5.0f}"
                    )

            # ── 2. Compute GAE advantages ─────────────────────────────────
            last_value = self.agent.get_value(obs)
            self.buffer.compute_advantages(last_value, last_done=done)

            # ── 3. PPO update ─────────────────────────────────────────────
            update_metrics = self.agent.update(
                self.buffer,
                n_epochs   = self.config.n_epochs,
                batch_size = self.config.batch_size,
            )
            self.n_updates += 1

            for key, val in update_metrics.items():
                self.logger.log_scalar(f"train/{key}", val, self.global_step)

            # ── 4. Periodic evaluation ────────────────────────────────────
            steps_since_eval = self.global_step % self.config.eval_freq
            if steps_since_eval < self.config.n_steps:
                eval_mean, eval_std = self._evaluate()
                self.logger.log_scalar(
                    "eval/mean_episode_reward", eval_mean, self.global_step
                )
                self.logger.log_scalar(
                    "eval/std_episode_reward", eval_std, self.global_step
                )
                print(
                    f"\n  [eval]  step {self.global_step:>8,d}"
                    f"  |  reward {eval_mean:.2f} +/- {eval_std:.2f}\n"
                )
                self.agent.save(
                    Path(self.config.save_dir) / f"step_{self.global_step}"
                )

        # ── Final save ────────────────────────────────────────────────────
        eval_mean, eval_std = self._evaluate()
        print(f"\n{'-'*58}")
        print(f"  Training complete  |  final eval reward: {eval_mean:.2f} +/- {eval_std:.2f}")
        print(f"{'-'*58}\n")

        self.agent.save(Path(self.config.save_dir) / "final")
        self.logger.close()

    # ── Evaluation ────────────────────────────────────────────────────────

    def _evaluate(self) -> Tuple[float, float]:
        """Run deterministic evaluation episodes on the eval environment.

        Uses the policy *mean* (no sampling) to measure true learned
        performance, unaffected by stochastic exploration noise.

        Returns:
            (mean_reward, std_reward) across ``config.eval_episodes``.
        """
        episode_rewards = []

        for _ in range(self.config.eval_episodes):
            obs, _ = self.eval_env.reset()
            done       = False
            ep_reward  = 0.0

            while not done:
                obs_t = torch.tensor(
                    obs, dtype=torch.float32
                ).unsqueeze(0).to(self.agent.device)

                with torch.no_grad():
                    dist   = self.agent.actor._distribution(obs_t)
                    action = dist.mean.squeeze(0).cpu().numpy()

                action = np.clip(
                    action,
                    self.eval_env.action_space.low,
                    self.eval_env.action_space.high,
                )
                obs, reward, terminated, truncated, _ = self.eval_env.step(action)
                done      = terminated or truncated
                ep_reward += reward

            episode_rewards.append(ep_reward)

        return float(np.mean(episode_rewards)), float(np.std(episode_rewards))
