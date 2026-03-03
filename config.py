"""
Hyperparameter configuration for PPO training.

All hyperparameters are centralised in a single dataclass so that
any experiment is fully described by a single config object, which
can be serialised to JSON for reproducibility or swept with tools
such as Optuna.

The defaults here are taken from Schulman et al. (2017) and are
known to work well on Pendulum-v1.  For a 6-DOF manipulator the
primary knobs to turn are `hidden_dim`, `n_steps`, and
`total_timesteps`.
"""

from dataclasses import dataclass
import torch


@dataclass
class PPOConfig:
    """Complete configuration for a PPO training run."""

    # ── Environment ──────────────────────────────────────────────────────
    env_id: str = "Pendulum-v1"
    seed: int = 42

    # ── Training schedule ────────────────────────────────────────────────
    total_timesteps: int = 500_000
    #: Steps collected per rollout before each parameter update.
    #: Larger values reduce variance of advantage estimates at the
    #: cost of staleness; 2 048 is the paper default.
    n_steps: int = 2_048

    # ── PPO hyperparameters ──────────────────────────────────────────────
    learning_rate: float = 3e-4
    #: Number of gradient-update epochs over the same rollout buffer.
    n_epochs: int = 10
    batch_size: int = 64
    #: Discount factor γ.
    gamma: float = 0.99
    #: GAE smoothing parameter λ.  λ=1 → Monte Carlo returns (high
    #: variance), λ=0 → one-step TD (high bias).  0.95 balances both.
    gae_lambda: float = 0.95
    #: PPO probability-ratio clip range ε.
    clip_epsilon: float = 0.2

    # ── Loss coefficients ────────────────────────────────────────────────
    #: Value-loss weight c₁.
    value_coef: float = 0.5
    #: Entropy-bonus weight c₂.  Set >0 to encourage exploration;
    #: keep near 0 for deterministic tasks like Pendulum.
    entropy_coef: float = 0.0

    # ── Gradient clipping ────────────────────────────────────────────────
    max_grad_norm: float = 0.5

    # ── Network architecture ─────────────────────────────────────────────
    hidden_dim: int = 64
    n_hidden_layers: int = 2

    # ── Observation / reward normalisation ───────────────────────────────
    #: Normalise observations with a running mean/variance estimator.
    #: Critical for sim-to-real: statistics are serialised with the
    #: policy and replayed on real sensor readings.
    normalize_observations: bool = True
    #: Normalise rewards by a running return standard deviation.
    normalize_rewards: bool = True

    # ── Logging & evaluation ─────────────────────────────────────────────
    #: Timesteps between deterministic evaluation episodes.
    eval_freq: int = 20_000
    eval_episodes: int = 10
    #: Timesteps between console log lines.
    log_freq: int = 2_048

    # ── Persistence ──────────────────────────────────────────────────────
    save_dir: str = "checkpoints"
    log_dir: str = "logs"

    # ── Hardware ─────────────────────────────────────────────────────────
    device: str = "cuda" if torch.cuda.is_available() else "cpu"
