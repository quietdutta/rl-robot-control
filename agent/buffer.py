"""
On-policy rollout buffer with Generalised Advantage Estimation (GAE).

The buffer collects exactly ``n_steps`` transitions from a single
environment, then computes advantage estimates and discarded-return
targets before yielding mini-batches for the PPO update.  It is
reset after every parameter update because PPO is strictly on-policy.

GAE (Schulman et al., 2016)
---------------------------
The recursive formula for the advantage estimate at step t is:

    δ_t   = r_t + γ · V(s_{t+1}) · (1 − d_t)  − V(s_t)
    Â_t  = δ_t + γ λ · (1 − d_t) · Â_{t+1}

where d_t ∈ {0, 1} is the terminal flag after step t.  Setting λ=1
recovers the full Monte-Carlo advantage (high variance), and λ=0
recovers the one-step TD residual (high bias).  λ=0.95 is the standard
empirical choice that balances the two.

Value targets for the critic are simply:

    R_t = Â_t + V(s_t)

References
----------
- Schulman et al., "High-Dimensional Continuous Control Using GAE", 2016.
  https://arxiv.org/abs/1506.02438
"""

from __future__ import annotations

from typing import Generator, NamedTuple

import numpy as np
import torch


class RolloutBatch(NamedTuple):
    """One mini-batch of transitions, ready for the PPO update step."""

    observations: torch.Tensor   # (B, obs_dim)
    actions: torch.Tensor        # (B, action_dim)
    old_log_probs: torch.Tensor  # (B,)
    advantages: torch.Tensor     # (B,)  — normalised over the full rollout
    returns: torch.Tensor        # (B,)


class RolloutBuffer:
    """Fixed-size buffer for on-policy data collection.

    Args:
        n_steps:     Number of environment steps to collect per rollout.
        obs_dim:     Observation-space dimensionality.
        action_dim:  Action-space dimensionality.
        gamma:       Discount factor γ.
        gae_lambda:  GAE smoothing parameter λ.
        device:      Device for the tensors yielded by ``get_batches``.
    """

    def __init__(
        self,
        n_steps: int,
        obs_dim: int,
        action_dim: int,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        device: str = "cpu",
    ) -> None:
        self.n_steps = n_steps
        self.obs_dim = obs_dim
        self.action_dim = action_dim
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.device = device

        self._reset_storage()

    # ── Internal helpers ──────────────────────────────────────────────────

    def _reset_storage(self) -> None:
        self.observations = np.zeros((self.n_steps, self.obs_dim), dtype=np.float32)
        self.actions      = np.zeros((self.n_steps, self.action_dim), dtype=np.float32)
        self.rewards      = np.zeros(self.n_steps, dtype=np.float32)
        # dones[t] = 1 if the episode terminated *after* step t.
        self.dones        = np.zeros(self.n_steps, dtype=np.float32)
        self.values       = np.zeros(self.n_steps, dtype=np.float32)
        self.log_probs    = np.zeros(self.n_steps, dtype=np.float32)

        # Filled by compute_advantages().
        self.advantages   = np.zeros(self.n_steps, dtype=np.float32)
        self.returns      = np.zeros(self.n_steps, dtype=np.float32)

        self.pos  = 0
        self.full = False

    # ── Public API ────────────────────────────────────────────────────────

    def add(
        self,
        obs: np.ndarray,
        action: np.ndarray,
        reward: float,
        done: bool,
        value: float,
        log_prob: float,
    ) -> None:
        """Append one transition to the buffer.

        Args:
            obs:      Observation before the action.
            action:   Action sampled from the policy.
            reward:   Scalar reward received.
            done:     Whether this step terminated the episode.
            value:    Critic's estimate V(obs).
            log_prob: Log-probability of *action* under the current policy.
        """
        self.observations[self.pos] = obs
        self.actions[self.pos]      = action
        self.rewards[self.pos]      = reward
        self.dones[self.pos]        = float(done)
        self.values[self.pos]       = value
        self.log_probs[self.pos]    = log_prob

        self.pos += 1
        if self.pos == self.n_steps:
            self.full = True

    def compute_advantages(self, last_value: float, last_done: bool) -> None:
        """Compute GAE advantages and discounted return targets.

        Must be called once the buffer is full, before iterating batches.

        Args:
            last_value: Critic's value estimate V(s_{T+1}), the state
                        immediately after the last collected step.
            last_done:  Whether the last step was a terminal transition.
        """
        assert self.full, "Buffer must be full before computing advantages."

        last_gae = 0.0

        for t in reversed(range(self.n_steps)):
            if t == self.n_steps - 1:
                next_non_terminal = 1.0 - float(last_done)
                next_value        = last_value
            else:
                # dones[t] == 1 ↔ episode ended at step t ↔ s_{t+1} is
                # the initial state of a new episode; do not bootstrap.
                next_non_terminal = 1.0 - self.dones[t]
                next_value        = self.values[t + 1]

            delta    = self.rewards[t] + self.gamma * next_value * next_non_terminal - self.values[t]
            last_gae = delta + self.gamma * self.gae_lambda * next_non_terminal * last_gae
            self.advantages[t] = last_gae

        # Returns serve as critic regression targets.
        self.returns = self.advantages + self.values

    def get_batches(self, batch_size: int) -> Generator[RolloutBatch, None, None]:
        """Yield randomly ordered mini-batches from the full rollout.

        Advantages are normalised to zero mean / unit std over the whole
        rollout before batching.  This is a variance-reduction trick that
        has become standard practice (SB3, CleanRL, etc.).

        Args:
            batch_size: Number of transitions per mini-batch.

        Yields:
            ``RolloutBatch`` named tuples on ``self.device``.
        """
        assert self.full, "Buffer must be full before iterating batches."

        # Move everything to tensors once; index on GPU/CPU as needed.
        obs_t  = torch.tensor(self.observations, device=self.device)
        act_t  = torch.tensor(self.actions,      device=self.device)
        lp_t   = torch.tensor(self.log_probs,    device=self.device)
        adv_t  = torch.tensor(self.advantages,   device=self.device)
        ret_t  = torch.tensor(self.returns,      device=self.device)

        # Advantage normalisation over the full rollout.
        adv_t = (adv_t - adv_t.mean()) / (adv_t.std() + 1e-8)

        indices = np.random.permutation(self.n_steps)
        start   = 0
        while start < self.n_steps:
            idx = indices[start : start + batch_size]
            yield RolloutBatch(
                observations  = obs_t[idx],
                actions       = act_t[idx],
                old_log_probs = lp_t[idx],
                advantages    = adv_t[idx],
                returns       = ret_t[idx],
            )
            start += batch_size

    def reset(self) -> None:
        """Clear the buffer in preparation for the next rollout."""
        self._reset_storage()
