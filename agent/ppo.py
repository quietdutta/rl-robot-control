"""
Proximal Policy Optimisation (PPO-Clip) agent.

Implements the clipped surrogate objective from Schulman et al. (2017).
The key insight is that the importance-sampling ratio r_t(θ) between
the current and old policy is constrained to the interval [1−ε, 1+ε]
before it can amplify an advantage signal, preventing the large policy
updates that cause performance collapse under vanilla policy gradient.

The total loss minimised at each update step is:

    L(θ) = −L_CLIP(θ) + c₁ · L_VF(θ) − c₂ · L_ENT(θ)

where:
    L_CLIP = E_t[ min( r_t(θ) · Â_t,  clip(r_t(θ), 1−ε, 1+ε) · Â_t ) ]
    L_VF   = E_t[ (V_φ(s_t) − R_t)² ]
    L_ENT  = E_t[ H(π_θ(·|s_t)) ]

Reference
---------
Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
https://arxiv.org/abs/1707.06347
"""

from __future__ import annotations

from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

from .buffer import RolloutBuffer, RolloutBatch
from .networks import ActorNetwork, CriticNetwork


class PPOAgent:
    """PPO agent with separate actor and critic networks.

    Manages network forward passes, action sampling during rollout
    collection, and the PPO parameter update step.

    Args:
        obs_dim:         Observation-space dimensionality.
        action_dim:      Action-space dimensionality.
        hidden_dim:      Width of each hidden layer.
        n_hidden_layers: Depth of each network.
        learning_rate:   Adam learning rate.
        clip_epsilon:    PPO clip parameter ε.
        value_coef:      Value-loss coefficient c₁.
        entropy_coef:    Entropy-bonus coefficient c₂.
        max_grad_norm:   Maximum ℓ₂ norm for gradient clipping.
        device:          PyTorch device string.
    """

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        n_hidden_layers: int = 2,
        learning_rate: float = 3e-4,
        clip_epsilon: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.0,
        max_grad_norm: float = 0.5,
        device: str = "cpu",
    ) -> None:
        self.clip_epsilon  = clip_epsilon
        self.value_coef    = value_coef
        self.entropy_coef  = entropy_coef
        self.max_grad_norm = max_grad_norm
        self.device        = torch.device(device)

        self.actor  = ActorNetwork(obs_dim, action_dim, hidden_dim, n_hidden_layers).to(self.device)
        self.critic = CriticNetwork(obs_dim, hidden_dim, n_hidden_layers).to(self.device)

        # A single Adam optimiser over all parameters.  eps=1e-5 follows
        # Stable Baselines 3 to improve numerical stability on GPUs.
        self.optimizer = optim.Adam(
            list(self.actor.parameters()) + list(self.critic.parameters()),
            lr=learning_rate,
            eps=1e-5,
        )

    # ── Action sampling (called during rollout collection) ────────────────

    @torch.no_grad()
    def get_action_and_value(
        self, obs: np.ndarray
    ) -> Tuple[np.ndarray, float, float]:
        """Sample an action and compute its log-probability and state value.

        Decorated with ``@torch.no_grad()`` to skip autograd bookkeeping
        during the data-collection phase.

        Args:
            obs: Flat observation array of shape ``(obs_dim,)``.

        Returns:
            action:   Sampled action array of shape ``(action_dim,)``.
            log_prob: Scalar log-probability of the action.
            value:    Scalar state-value estimate V(obs).
        """
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        action, log_prob = self.actor.get_action(obs_t)
        value = self.critic(obs_t)
        return (
            action.squeeze(0).cpu().numpy(),
            log_prob.item(),
            value.item(),
        )

    @torch.no_grad()
    def get_value(self, obs: np.ndarray) -> float:
        """Evaluate V(obs) without gradient tracking.

        Used to bootstrap the advantage estimate at the end of a rollout.

        Args:
            obs: Flat observation array of shape ``(obs_dim,)``.

        Returns:
            Scalar value estimate.
        """
        obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
        return self.critic(obs_t).item()

    # ── Parameter update ──────────────────────────────────────────────────

    def update(
        self,
        buffer: RolloutBuffer,
        n_epochs: int,
        batch_size: int,
    ) -> Dict[str, float]:
        """Run ``n_epochs`` of PPO updates over the collected rollout.

        Args:
            buffer:     A filled ``RolloutBuffer`` (``compute_advantages``
                        must have been called).
            n_epochs:   Number of passes over the rollout data.
            batch_size: Mini-batch size for each gradient step.

        Returns:
            Dictionary mapping metric names to their mean value over all
            gradient steps in this update phase.
        """
        metrics: Dict[str, list] = {
            "policy_loss":   [],
            "value_loss":    [],
            "entropy":       [],
            "approx_kl":     [],
            "clip_fraction": [],
        }

        for _ in range(n_epochs):
            for batch in buffer.get_batches(batch_size):
                loss, batch_metrics = self._compute_loss(batch)

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(
                    list(self.actor.parameters()) + list(self.critic.parameters()),
                    self.max_grad_norm,
                )
                self.optimizer.step()

                for key, val in batch_metrics.items():
                    metrics[key].append(val)

        return {k: float(np.mean(v)) for k, v in metrics.items()}

    def _compute_loss(
        self, batch: RolloutBatch
    ) -> Tuple[torch.Tensor, Dict[str, float]]:
        """Compute the PPO total loss and diagnostic metrics for one mini-batch.

        Args:
            batch: Mini-batch from the rollout buffer.

        Returns:
            loss:    Scalar loss tensor (autograd graph attached).
            metrics: Dictionary of detached scalar diagnostics.
        """
        new_log_probs, entropy = self.actor.evaluate_actions(batch.observations, batch.actions)
        new_values             = self.critic(batch.observations)

        # ── Importance-sampling ratio r_t(θ) ────────────────────────────
        # Computed in log-space for numerical stability:
        #   log r = log π_θ(a|s) − log π_{θ_old}(a|s)
        log_ratio = new_log_probs - batch.old_log_probs
        ratio     = log_ratio.exp()

        # Approximate KL divergence using the Schulman (2017) estimator:
        #   KL ≈ E[(r − 1) − log r]
        # This is unbiased and always non-negative, unlike the naive (r−1)²/2.
        with torch.no_grad():
            approx_kl    = ((ratio - 1.0) - log_ratio).mean().item()
            clip_fraction = ((ratio - 1.0).abs() > self.clip_epsilon).float().mean().item()

        # ── Clipped surrogate policy loss ────────────────────────────────
        policy_loss_unclipped = batch.advantages * ratio
        policy_loss_clipped   = batch.advantages * ratio.clamp(
            1.0 - self.clip_epsilon, 1.0 + self.clip_epsilon
        )
        # We take the pessimistic (minimum) of the two, then negate
        # because PyTorch minimises the loss.
        policy_loss = -torch.min(policy_loss_unclipped, policy_loss_clipped).mean()

        # ── Value function loss (MSE against GAE returns) ────────────────
        value_loss = nn.functional.mse_loss(new_values, batch.returns)

        # ── Entropy bonus (exploration regulariser) ───────────────────────
        # Negative because we want to *maximise* entropy.
        entropy_loss = -entropy.mean()

        total_loss = (
            policy_loss
            + self.value_coef  * value_loss
            + self.entropy_coef * entropy_loss
        )

        return total_loss, {
            "policy_loss":   policy_loss.item(),
            "value_loss":    value_loss.item(),
            "entropy":       -entropy_loss.item(),  # Report positive entropy
            "approx_kl":     approx_kl,
            "clip_fraction": clip_fraction,
        }

    # ── Persistence ───────────────────────────────────────────────────────

    def save(self, path: Path | str) -> None:
        """Serialise actor and critic weights to ``path/``.

        Creates the directory if it does not exist.
        """
        path = Path(path)
        path.mkdir(parents=True, exist_ok=True)
        torch.save(self.actor.state_dict(),  path / "actor.pt")
        torch.save(self.critic.state_dict(), path / "critic.pt")

    def load(self, path: Path | str) -> None:
        """Load weights from a checkpoint directory.

        Switches both networks to eval mode after loading.
        """
        path = Path(path)
        self.actor.load_state_dict(
            torch.load(path / "actor.pt", map_location=self.device)
        )
        self.critic.load_state_dict(
            torch.load(path / "critic.pt", map_location=self.device)
        )
        self.actor.eval()
        self.critic.eval()
