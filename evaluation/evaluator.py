"""
Post-training evaluation and visualisation utilities.

Provides three kinds of output:

1. **Summary statistics** — mean/std/min/max return over N deterministic
   rollouts.  The primary metric used to compare experiments.

2. **Rollout trajectory plot** — time-series of observations and applied
   control for a single episode.  Useful for diagnosing oscillatory
   behaviour or poor convergence before full deployment.

3. **Learning-curve plot** — training and evaluation reward versus
   environment steps, loaded from the JSON log written by
   ``TrainingLogger``.

Sim-to-real note
----------------
These utilities can be adapted for hardware evaluation by substituting
the Gymnasium environment with a real-robot interface that exposes the
same ``reset() → obs, step(action) → (obs, reward, done, …)`` API.
Only the reward signal changes; the policy, normalisation, and network
remain identical.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Dict, List, Optional, Tuple

import matplotlib.pyplot as plt
import matplotlib.gridspec as gridspec
import numpy as np
import torch

from agent.ppo import PPOAgent
from envs.pendulum_wrapper import NormalizedEnv
from config import PPOConfig


class PolicyEvaluator:
    """Evaluate a trained PPO policy and produce diagnostic visualisations.

    Args:
        agent:  A loaded ``PPOAgent`` (call ``agent.load(path)`` first).
        env:    Evaluation environment.
        config: ``PPOConfig`` used during training (for device, etc.).
    """

    def __init__(
        self,
        agent: PPOAgent,
        env: NormalizedEnv,
        config: PPOConfig,
    ) -> None:
        self.agent  = agent
        self.env    = env
        self.device = torch.device(config.device)

    # ── Single-episode rollout ────────────────────────────────────────────

    def run_episode(
        self, deterministic: bool = True
    ) -> Tuple[np.ndarray, np.ndarray, float]:
        """Execute one episode and record the trajectory.

        Args:
            deterministic: If ``True``, use the policy mean (no noise).
                           Set to ``False`` to include exploration noise.

        Returns:
            observations: Array of shape ``(T, obs_dim)``.
            actions:      Array of shape ``(T, action_dim)``.
            total_reward: Cumulative undiscounted episode return.
        """
        obs_list, act_list = [], []
        total_reward = 0.0

        obs, _ = self.env.reset()
        done   = False

        while not done:
            obs_list.append(obs.copy())

            obs_t = torch.tensor(
                obs, dtype=torch.float32, device=self.device
            ).unsqueeze(0)

            with torch.no_grad():
                if deterministic:
                    dist   = self.agent.actor._distribution(obs_t)
                    action = dist.mean.squeeze(0).cpu().numpy()
                else:
                    action, _ = self.agent.actor.get_action(obs_t)
                    action    = action.squeeze(0).cpu().numpy()

            action = np.clip(
                action,
                self.env.action_space.low,
                self.env.action_space.high,
            )
            obs, reward, terminated, truncated, _ = self.env.step(action)
            done = terminated or truncated

            act_list.append(action.copy())
            total_reward += reward

        return np.array(obs_list), np.array(act_list), total_reward

    # ── Aggregate evaluation ──────────────────────────────────────────────

    def evaluate(
        self,
        n_episodes: int = 20,
        deterministic: bool = True,
    ) -> Dict[str, float]:
        """Run multiple episodes and compute return summary statistics.

        Args:
            n_episodes:    Number of evaluation episodes.
            deterministic: Whether to use the deterministic policy.

        Returns:
            Dictionary with keys ``mean``, ``std``, ``min``, ``max``,
            ``median``.
        """
        rewards = [
            self.run_episode(deterministic=deterministic)[2]
            for _ in range(n_episodes)
        ]
        return {
            "mean":   float(np.mean(rewards)),
            "std":    float(np.std(rewards)),
            "min":    float(np.min(rewards)),
            "max":    float(np.max(rewards)),
            "median": float(np.median(rewards)),
        }

    # ── Visualisations ────────────────────────────────────────────────────

    def plot_episode(self, save_path: Optional[str] = None) -> None:
        """Plot a single deterministic episode: observations and control.

        The four subplots show:
          * Angle encoding (cos θ, sin θ) — normalised
          * Angular velocity θ̇ — normalised
          * Applied torque u
          * Reconstructed pendulum angle (degrees) from atan2(sin θ, cos θ)

        Args:
            save_path: Path to save the figure (PNG/PDF).  If ``None``,
                       the figure is displayed interactively.
        """
        observations, actions, total_reward = self.run_episode(deterministic=True)
        T = len(observations)
        t = np.arange(T)

        fig = plt.figure(figsize=(12, 7))
        fig.suptitle(
            f"Pendulum-v1 — Deterministic Policy Rollout"
            f"  |  Return: {total_reward:.2f}",
            fontsize=13,
        )
        gs = gridspec.GridSpec(2, 2, figure=fig, hspace=0.45, wspace=0.35)

        # cos(θ) and sin(θ)
        ax = fig.add_subplot(gs[0, 0])
        ax.plot(t, observations[:, 0], label=r"$\cos\theta$")
        ax.plot(t, observations[:, 1], label=r"$\sin\theta$", linestyle="--")
        ax.set_title("Angle encoding (normalised)")
        ax.set_xlabel("Timestep")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # Angular velocity
        ax = fig.add_subplot(gs[0, 1])
        ax.plot(t, observations[:, 2], color="tab:green")
        ax.set_title(r"Angular velocity $\dot\theta$ (normalised)")
        ax.set_xlabel("Timestep")
        ax.grid(alpha=0.3)

        # Applied torque
        ax = fig.add_subplot(gs[1, 0])
        ax.plot(t, actions[:, 0], color="tab:red")
        low, high = self.env.action_space.low[0], self.env.action_space.high[0]
        ax.axhline(high, color="gray", linestyle="--", linewidth=0.8, label="Bounds")
        ax.axhline(low,  color="gray", linestyle="--", linewidth=0.8)
        ax.set_title("Applied torque u")
        ax.set_xlabel("Timestep")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # Reconstructed angle in degrees
        ax = fig.add_subplot(gs[1, 1])
        angle_deg = np.rad2deg(np.arctan2(observations[:, 1], observations[:, 0]))
        ax.plot(t, angle_deg, color="tab:purple")
        ax.axhline(0, color="gray", linestyle="--", linewidth=0.8, label="Upright")
        ax.set_title(r"Reconstructed $\theta$ (degrees)")
        ax.set_xlabel("Timestep")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved rollout plot -> {save_path}")
        else:
            plt.show()
        plt.close(fig)

    def plot_learning_curves(
        self,
        log_path: str,
        save_path: Optional[str] = None,
    ) -> None:
        """Plot training and evaluation reward curves from a JSON log.

        Args:
            log_path:  Path to the ``training_log.json`` file produced
                       by ``TrainingLogger``.
            save_path: Path to save the figure.  ``None`` → interactive.
        """
        with open(log_path) as fh:
            log: Dict[str, List] = json.load(fh)

        fig, axes = plt.subplots(1, 2, figsize=(14, 5))
        fig.suptitle("PPO on Pendulum-v1 — Training Curves", fontsize=13)

        # Training reward (smoothed)
        ax = axes[0]
        if "train/mean_episode_reward" in log:
            steps, rewards = zip(*log["train/mean_episode_reward"])
            steps   = list(steps)
            rewards = list(rewards)
            ax.plot(steps, rewards, alpha=0.35, color="tab:blue", label="Episode reward")
            window   = min(30, len(rewards))
            smoothed = np.convolve(rewards, np.ones(window) / window, mode="valid")
            ax.plot(
                steps[window - 1:], smoothed,
                color="tab:blue", linewidth=2,
                label=f"Rolling mean ({window} ep.)",
            )
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Mean episode reward")
        ax.set_title("Training reward")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        # Evaluation reward with error bars
        ax = axes[1]
        if "eval/mean_episode_reward" in log and "eval/std_episode_reward" in log:
            eval_steps,   eval_means = zip(*log["eval/mean_episode_reward"])
            _,            eval_stds  = zip(*log["eval/std_episode_reward"])
            ax.errorbar(
                list(eval_steps),
                list(eval_means),
                yerr=list(eval_stds),
                fmt="-o",
                capsize=4,
                color="tab:orange",
                label="Eval reward ± std",
            )
        ax.set_xlabel("Environment steps")
        ax.set_ylabel("Mean episode reward")
        ax.set_title("Evaluation reward (deterministic policy)")
        ax.legend(fontsize=9)
        ax.grid(alpha=0.3)

        plt.tight_layout()
        if save_path:
            fig.savefig(save_path, dpi=150, bbox_inches="tight")
            print(f"Saved learning curves -> {save_path}")
        else:
            plt.show()
        plt.close(fig)
