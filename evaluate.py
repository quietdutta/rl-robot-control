"""
Evaluate a trained PPO policy checkpoint.

Usage
-----
Evaluate the final checkpoint (20 episodes, no rendering):
    python evaluate.py --checkpoint checkpoints/final

Render a live episode and save a trajectory plot:
    python evaluate.py --checkpoint checkpoints/final --render --save-plot rollout.png

Plot training curves from a log file:
    python evaluate.py --checkpoint checkpoints/final --plot-curves logs/training_log.json
"""

import argparse
from pathlib import Path

from config import PPOConfig
from agent.ppo import PPOAgent
from envs.pendulum_wrapper import make_pendulum_env
from evaluation.evaluator import PolicyEvaluator


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate a trained PPO policy",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--checkpoint", type=str, required=True,
        help="Path to checkpoint directory (e.g. checkpoints/final)",
    )
    parser.add_argument("--episodes",    type=int,  default=20)
    parser.add_argument("--render",      action="store_true")
    parser.add_argument("--save-plot",   type=str,  default=None,
                        help="Save rollout trajectory plot to this path")
    parser.add_argument("--plot-curves", type=str,  default=None,
                        help="Path to training_log.json for learning curves")
    return parser.parse_args()


def main() -> None:
    args   = parse_args()
    config = PPOConfig()

    render_mode = "human" if args.render else None
    env = make_pendulum_env(
        normalize_obs    = config.normalize_observations,
        normalize_reward = False,   # Always evaluate in the original reward scale
        render_mode      = render_mode,
    )

    obs_dim    = env.observation_space.shape[0]
    action_dim = env.action_space.shape[0]

    agent = PPOAgent(
        obs_dim         = obs_dim,
        action_dim      = action_dim,
        hidden_dim      = config.hidden_dim,
        n_hidden_layers = config.n_hidden_layers,
        device          = config.device,
    )
    agent.load(Path(args.checkpoint))
    print(f"\nLoaded checkpoint from: {args.checkpoint}")

    evaluator = PolicyEvaluator(agent=agent, env=env, config=config)

    # ── Summary statistics ────────────────────────────────────────────────
    print(f"\nEvaluating {args.episodes} deterministic episodes ...")
    stats = evaluator.evaluate(n_episodes=args.episodes, deterministic=True)

    print("\n-- Evaluation Results ----------------------------------")
    print(f"  mean   : {stats['mean']:>8.2f}")
    print(f"  std    : {stats['std']:>8.2f}")
    print(f"  median : {stats['median']:>8.2f}")
    print(f"  min    : {stats['min']:>8.2f}")
    print(f"  max    : {stats['max']:>8.2f}")
    print("--------------------------------------------------------")

    # ── Rollout trajectory plot ───────────────────────────────────────────
    if args.save_plot or args.render:
        evaluator.plot_episode(save_path=args.save_plot)

    # ── Learning curves ───────────────────────────────────────────────────
    if args.plot_curves:
        evaluator.plot_learning_curves(log_path=args.plot_curves)

    env.close()


if __name__ == "__main__":
    main()
