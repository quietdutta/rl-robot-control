# PPO from Scratch — Towards Robotic Arm Control

Minimal PyTorch implementation of PPO-Clip (Schulman et al., 2017) trained on
Gymnasium's `Pendulum-v1` continuous control task.  Written as a foundation
study for a bachelor thesis on sim-to-real transfer for the
[PAROL6](https://github.com/PCrnjak/PAROL6-Desktop-robot-arm) 6-DOF desktop
robot arm.  No RL framework dependencies — every design decision is traceable
to the source literature.

---

## Result

![Learning curves — 500k steps, entropy_coef=0.01](learning_curves.png)

500k environment steps on CPU (~5 min).  The policy climbs steadily from
near-random performance (~−1500) toward the expert target (~−200), with
evaluation variance tightening as training progresses.  Establishing a clear,
reproducible learning signal on a continuous control task is the primary goal
of this baseline; the architecture and training loop are designed to scale
directly to a 6-DOF manipulator without algorithmic changes.

---

## Project Structure

```
rl-robot-control/
├── config.py                # All hyperparameters in one dataclass
├── train.py                 # Entry point
├── evaluate.py              # Checkpoint loading, statistics, plots
├── agent/
│   ├── networks.py          # ActorNetwork, CriticNetwork (orthogonal init)
│   ├── buffer.py            # RolloutBuffer + GAE(λ) advantage estimation
│   └── ppo.py               # PPO-Clip update step, save/load
├── envs/
│   └── pendulum_wrapper.py  # NormalizedEnv with serialisable obs statistics
├── training/
│   └── trainer.py           # Rollout collection loop, periodic evaluation
├── evaluation/
│   └── evaluator.py         # Deterministic rollouts, matplotlib figures
└── utils/
    └── logger.py            # TensorBoard + JSON scalar logger
```

---

## Algorithm

PPO constrains each policy update by clipping the importance-sampling ratio
`r_t = π_θ / π_θ_old` into `[1−ε, 1+ε]`, preventing the large gradient steps
that cause performance collapse under vanilla policy gradient.  The loss is:

```
L = −E[min(r_t·Â_t,  clip(r_t, 1−ε, 1+ε)·Â_t)]  +  c₁·L_VF  −  c₂·L_ENT
```

Advantage estimates use GAE(λ=0.95).  The actor and critic are separate
tanh-MLPs with orthogonal weight initialisation; policy variance is a
state-independent learnable parameter (more stable than state-dependent σ).

---

## Usage

```bash
pip install -r requirements.txt

# Train — flags used for the result above
python train.py --entropy-coef 0.01 --no-normalize-reward

# Evaluate a checkpoint (20 deterministic episodes)
python evaluate.py --checkpoint checkpoints/final

# Save a trajectory plot and learning curves
python evaluate.py --checkpoint checkpoints/final \
    --save-plot rollout.png \
    --plot-curves logs/training_log.json

# Live TensorBoard monitoring
tensorboard --logdir logs/
```

---

## Adapting for the PAROL6

The environment wrapper (`envs/`) is the only file that needs replacing.
The network, buffer, PPO update, and normalisation layer are hardware-agnostic.

| Component | Pendulum (this repo) | PAROL6 (thesis target) |
|---|---|---|
| `obs_dim` | 3 | 12–18  (q, q̇, end-effector pose) |
| `action_dim` | 1 | 6  (joint velocity commands) |
| `hidden_dim` | 64 | 256 |
| Action bounds | ±2 N·m | URDF joint limits per axis |
| Obs normalisation | `save_stats()` / `load_stats()` | Ship `.npz` with policy weights |

The single `np.clip` call in `trainer.py` before `env.step()` is where URDF
joint limits replace the Pendulum torque range.

---

## Future Work / Thesis Direction

**Sim-to-real transfer** — Load the PAROL6 URDF into MuJoCo or PyBullet,
train the policy in simulation, then transfer to hardware using the
serialised normalisation statistics (`NormalizedEnv.save_stats()`).  The
policy network requires no modification; only the sensor pre-processing must
match between sim and real.

**Domain randomisation** — Add a wrapper that perturbs link masses, joint
friction coefficients, and motor gains at each episode reset.  Training across
a distribution of dynamics forces the policy to learn behaviours robust to
the modelling gap between simulation and hardware.  The PPO loop is unchanged;
only a new `envs/` wrapper is needed.

**Joint space control** — Replace the scalar torque action with 6-DOF joint
velocity commands and define a dense reward penalising end-effector distance
to a goal pose, joint velocity magnitude, and effort — the same quadratic
structure as Pendulum but scaled to the manipulation task.

---

## References

- Schulman et al. (2017). *Proximal Policy Optimization Algorithms.* [arXiv:1707.06347](https://arxiv.org/abs/1707.06347)
- Schulman et al. (2016). *High-Dimensional Continuous Control Using GAE.* [arXiv:1506.02438](https://arxiv.org/abs/1506.02438)
- Saxe et al. (2013). *Exact solutions to the nonlinear dynamics of learning in deep linear neural networks.* [arXiv:1312.6120](https://arxiv.org/abs/1312.6120)
- Raffin et al. (2021). *Stable-Baselines3: Reliable Reinforcement Learning Implementations.* JMLR. [20-1364](https://jmlr.org/papers/v22/20-1364.html)
