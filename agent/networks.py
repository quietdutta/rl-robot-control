"""
Actor-Critic neural network architectures for continuous control.

Both networks are structurally identical MLPs that differ only in
their output heads.  The design follows the PPO reference implementation
(Schulman et al., 2017) and Stable Baselines 3:

  - Separate actor and critic parameters to avoid gradient interference
    between the policy and value objectives.
  - Orthogonal weight initialisation (Saxe et al., 2013), which has
    been empirically shown to speed up training in deep RL.
  - Tanh activations: bounded outputs keep activations in a well-scaled
    range and work well with the orthogonal initialiser.
  - State-independent log-std for the policy: a single learnable
    parameter per action dimension avoids the well-documented instability
    of state-dependent variance in continuous PPO.

Sim-to-real note
----------------
When deploying to a real 6-DOF arm the only change needed at the network
level is `obs_dim` (joint positions + velocities + optional force/torque
readings) and `action_dim` (one per joint).  The architecture itself
scales directly.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn as nn
from torch.distributions import Normal
from typing import Tuple


# ── Utilities ────────────────────────────────────────────────────────────────

def orthogonal_init(module: nn.Module, gain: float = 1.0) -> nn.Module:
    """Apply orthogonal initialisation to a Linear layer.

    The standard gain choices are:
      * √2 for hidden layers with Tanh activation
      * 0.01 for the actor output (keeps initial means near zero)
      * 1.0  for the critic output

    Args:
        module: Module to initialise in-place.
        gain:   Scaling factor applied to the weight matrix.

    Returns:
        The same module, initialised.
    """
    if isinstance(module, nn.Linear):
        nn.init.orthogonal_(module.weight, gain=gain)
        nn.init.zeros_(module.bias)
    return module


def build_mlp(
    input_dim: int,
    output_dim: int,
    hidden_dim: int,
    n_hidden_layers: int,
    output_gain: float = 1.0,
) -> nn.Sequential:
    """Construct a Tanh-activated MLP with orthogonal initialisation.

    Args:
        input_dim:       Number of input features.
        output_dim:      Number of output features.
        hidden_dim:      Width of each hidden layer.
        n_hidden_layers: Depth (number of hidden layers).
        output_gain:     Orthogonal-init gain for the final linear layer.

    Returns:
        A ``nn.Sequential`` MLP ready for use.
    """
    layers: list[nn.Module] = []
    in_features = input_dim

    for _ in range(n_hidden_layers):
        linear = orthogonal_init(nn.Linear(in_features, hidden_dim), gain=np.sqrt(2))
        layers.extend([linear, nn.Tanh()])
        in_features = hidden_dim

    output_layer = orthogonal_init(nn.Linear(in_features, output_dim), gain=output_gain)
    layers.append(output_layer)

    return nn.Sequential(*layers)


# ── Actor ─────────────────────────────────────────────────────────────────────

class ActorNetwork(nn.Module):
    """Stochastic Gaussian policy π_θ(a | s) for continuous action spaces.

    The policy is parameterised as a factored Gaussian:

        π_θ(a | s) = ∏ᵢ  N(μ_θ(s)ᵢ, σᵢ²)

    where μ_θ(s) is produced by the MLP and log σ is a **state-independent**
    learnable vector.  This is the standard choice for PPO on continuous
    tasks; it avoids the vanishing-gradient issues associated with
    state-dependent variance networks.

    Args:
        obs_dim:        Dimensionality of the observation vector.
        action_dim:     Dimensionality of the action vector.
        hidden_dim:     Width of each hidden layer.
        n_hidden_layers: Number of hidden layers.
    """

    # Empirically stable bounds for log σ.
    _LOG_STD_MIN: float = -5.0
    _LOG_STD_MAX: float = 2.0

    def __init__(
        self,
        obs_dim: int,
        action_dim: int,
        hidden_dim: int = 64,
        n_hidden_layers: int = 2,
    ) -> None:
        super().__init__()

        # Small output gain (0.01) keeps initial action means near zero,
        # which reduces early-training variance due to large random actions.
        self.mean_net = build_mlp(
            obs_dim, action_dim, hidden_dim, n_hidden_layers, output_gain=0.01
        )

        # Single learnable log-std, shared across all states.
        self.log_std = nn.Parameter(torch.zeros(action_dim))

    def _distribution(self, obs: torch.Tensor) -> Normal:
        """Return the action distribution N(μ_θ(obs), σ²) for a batch."""
        mean = self.mean_net(obs)
        log_std = self.log_std.clamp(self._LOG_STD_MIN, self._LOG_STD_MAX)
        return Normal(mean, log_std.exp())

    def get_action(self, obs: torch.Tensor) -> Tuple[torch.Tensor, torch.Tensor]:
        """Sample an action and compute its log-probability.

        Used during rollout collection (stochastic policy).

        Args:
            obs: Observation tensor of shape ``(batch, obs_dim)``.

        Returns:
            action:   Sampled action tensor of shape ``(batch, action_dim)``.
            log_prob: Summed log-probability of shape ``(batch,)``.
        """
        dist = self._distribution(obs)
        action = dist.sample()
        log_prob = dist.log_prob(action).sum(dim=-1)
        return action, log_prob

    def evaluate_actions(
        self, obs: torch.Tensor, actions: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        """Evaluate log-probabilities and entropy for *given* actions.

        Called during the PPO update to compute the importance-sampling
        ratio r_t(θ) = π_θ(a|s) / π_{θ_old}(a|s).

        Args:
            obs:     Observation tensor ``(batch, obs_dim)``.
            actions: Action tensor ``(batch, action_dim)``.

        Returns:
            log_prob: Log-probability of each action, shape ``(batch,)``.
            entropy:  Policy entropy, shape ``(batch,)``.
        """
        dist = self._distribution(obs)
        log_prob = dist.log_prob(actions).sum(dim=-1)
        entropy = dist.entropy().sum(dim=-1)
        return log_prob, entropy


# ── Critic ────────────────────────────────────────────────────────────────────

class CriticNetwork(nn.Module):
    """State-value function approximator V_φ(s).

    Estimates the expected discounted return from state s under the
    current policy.  Used solely to compute advantage estimates via GAE
    during training — it is **not** deployed to real hardware.

    Args:
        obs_dim:        Dimensionality of the observation vector.
        hidden_dim:     Width of each hidden layer.
        n_hidden_layers: Number of hidden layers.
    """

    def __init__(
        self,
        obs_dim: int,
        hidden_dim: int = 64,
        n_hidden_layers: int = 2,
    ) -> None:
        super().__init__()
        self.value_net = build_mlp(
            obs_dim, 1, hidden_dim, n_hidden_layers, output_gain=1.0
        )

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """Estimate the state value.

        Args:
            obs: Observation tensor ``(batch, obs_dim)``.

        Returns:
            Value estimates of shape ``(batch,)``.
        """
        return self.value_net(obs).squeeze(-1)
