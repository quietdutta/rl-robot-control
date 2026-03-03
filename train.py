"""
Entry point for PPO training on Pendulum-v1.

Usage
-----
Train with default hyperparameters:
    python train.py

Override specific settings:
    python train.py --total-timesteps 1000000 --seed 1
    python train.py --hidden-dim 128 --n-epochs 5
    python train.py --no-normalize-obs --no-normalize-reward

After training, checkpoints are saved under checkpoints/ and metrics
under logs/.  To visualise training progress:
    tensorboard --logdir logs/
"""

import argparse
import random

import numpy as np
import torch

from config import PPOConfig
from agent.ppo import PPOAgent
from envs.pendulum_wrapper import make_pendulum_env
from training.trainer import Trainer
from utils.logger import TrainingLogger


def set_global_seed(seed: int) -> None:
    """Seed Python, NumPy, and PyTorch for reproducibility."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def parse_args() -> PPOConfig:
    """Parse CLI arguments into a PPOConfig instance."""
    parser = argparse.ArgumentParser(
        description="Train PPO on Pendulum-v1",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )

    # Training schedule
    parser.add_argument("--total-timesteps", type=int,   default=500_000)
    parser.add_argument("--seed",            type=int,   default=42)
    parser.add_argument("--n-steps",         type=int,   default=2_048)
    parser.add_argument("--n-epochs",        type=int,   default=10)
    parser.add_argument("--batch-size",      type=int,   default=64)

    # Optimisation
    parser.add_argument("--learning-rate",   type=float, default=3e-4)
    parser.add_argument("--clip-epsilon",    type=float, default=0.2)
    parser.add_argument("--value-coef",      type=float, default=0.5)
    parser.add_argument("--entropy-coef",    type=float, default=0.0)

    # Architecture
    parser.add_argument("--hidden-dim",      type=int,   default=64)

    # Normalisation
    parser.add_argument("--no-normalize-obs",    action="store_true")
    parser.add_argument("--no-normalize-reward", action="store_true")

    # Paths
    parser.add_argument("--save-dir",        type=str,   default="checkpoints")
    parser.add_argument("--log-dir",         type=str,   default="logs")

    args = parser.parse_args()

    return PPOConfig(
        total_timesteps      = args.total_timesteps,
        seed                 = args.seed,
        n_steps              = args.n_steps,
        n_epochs             = args.n_epochs,
        batch_size           = args.batch_size,
        learning_rate        = args.learning_rate,
        clip_epsilon         = args.clip_epsilon,
        value_coef           = args.value_coef,
        entropy_coef         = args.entropy_coef,
        hidden_dim           = args.hidden_dim,
        normalize_observations = not args.no_normalize_obs,
        normalize_rewards    = not args.no_normalize_reward,
        save_dir             = args.save_dir,
        log_dir              = args.log_dir,
    )


def main() -> None:
    config = parse_args()

    print(f"\n{'='*58}")
    print(f"  PPO - Pendulum-v1")
    print(f"{'='*58}")
    print(f"  device           : {config.device}")
    print(f"  total_timesteps  : {config.total_timesteps:,}")
    print(f"  n_steps          : {config.n_steps}")
    print(f"  n_epochs         : {config.n_epochs}")
    print(f"  batch_size       : {config.batch_size}")
    print(f"  learning_rate    : {config.learning_rate}")
    print(f"  clip_epsilon     : {config.clip_epsilon}")
    print(f"  normalize obs    : {config.normalize_observations}")
    print(f"  normalize reward : {config.normalize_rewards}")
    print(f"  seed             : {config.seed}")
    print(f"{'='*58}")

    set_global_seed(config.seed)

    # ── Build environments ────────────────────────────────────────────────
    train_env = make_pendulum_env(
        normalize_obs    = config.normalize_observations,
        normalize_reward = config.normalize_rewards,
        seed             = config.seed,
    )
    # Evaluation environment: reward normalisation is intentionally
    # disabled so that reported returns are in the original reward scale.
    eval_env = make_pendulum_env(
        normalize_obs    = config.normalize_observations,
        normalize_reward = False,
        seed             = config.seed + 1,
    )

    obs_dim    = train_env.observation_space.shape[0]
    action_dim = train_env.action_space.shape[0]

    # ── Build agent ───────────────────────────────────────────────────────
    agent = PPOAgent(
        obs_dim         = obs_dim,
        action_dim      = action_dim,
        hidden_dim      = config.hidden_dim,
        n_hidden_layers = config.n_hidden_layers,
        learning_rate   = config.learning_rate,
        clip_epsilon    = config.clip_epsilon,
        value_coef      = config.value_coef,
        entropy_coef    = config.entropy_coef,
        max_grad_norm   = config.max_grad_norm,
        device          = config.device,
    )

    # ── Logger ────────────────────────────────────────────────────────────
    logger = TrainingLogger(log_dir=config.log_dir, use_tensorboard=True)

    # ── Train ─────────────────────────────────────────────────────────────
    trainer = Trainer(
        config   = config,
        agent    = agent,
        env      = train_env,
        eval_env = eval_env,
        logger   = logger,
    )
    trainer.train()

    train_env.close()
    eval_env.close()


if __name__ == "__main__":
    main()
