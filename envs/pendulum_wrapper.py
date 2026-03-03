"""
Gymnasium environment wrapper with running-statistics normalisation.

Raw sensor readings from physical hardware can span many orders of
magnitude across joints, which makes gradient-based optimisation
poorly conditioned.  This wrapper applies zero-mean / unit-variance
normalisation to observations and optionally scales rewards by a
running return standard deviation.

The normalisation statistics are maintained incrementally using
Welford's online algorithm (Welford, 1962), which is numerically
stable and requires O(1) storage.  After training, the statistics
are serialised alongside the policy weights and restored before
deployment, ensuring that real sensor readings pass through the
exact same pre-processing as the simulated ones.

Sim-to-real note
----------------
For a 6-DOF arm the workflow is:

1. Train in simulation → save policy + normalisation stats.
2. Before deploying: ``env.load_stats("obs_stats.npz")``.
3. On the real robot: feed raw joint readings into ``_normalize_obs``
   (or equivalently, instantiate ``NormalizedEnv`` with the saved
   stats loaded) and pass the result directly to the policy.

This zero-copy transfer of the normalisation layer is one reason why
separate normalisation wrappers are preferred over baking normalisation
into the network itself.
"""

from __future__ import annotations

from typing import Any, Dict, Optional, Tuple

import gymnasium as gym
import numpy as np


# ── Running statistics ────────────────────────────────────────────────────────

class RunningMeanStd:
    """Incrementally estimate the mean and variance of a stream of vectors.

    Uses Welford's numerically stable online algorithm.  Equivalent in
    behaviour to ``stable_baselines3.common.running_mean_std.RunningMeanStd``
    but implemented from scratch for transparency.

    Args:
        shape:   Shape of the input vectors (use ``()`` for scalars).
        epsilon: Initial pseudo-count; prevents division by zero at start.
    """

    def __init__(
        self,
        shape: Tuple[int, ...] = (),
        epsilon: float = 1e-4,
    ) -> None:
        self.mean  = np.zeros(shape, dtype=np.float64)
        self.var   = np.ones(shape,  dtype=np.float64)
        self.count = float(epsilon)

    def update(self, batch: np.ndarray) -> None:
        """Merge a new batch of observations into the running statistics.

        Args:
            batch: Array of shape ``(N, *shape)`` or ``(1, *shape)``.
        """
        batch_mean  = np.mean(batch, axis=0)
        batch_var   = np.var(batch,  axis=0)
        batch_count = batch.shape[0]
        self._update_from_moments(batch_mean, batch_var, batch_count)

    def _update_from_moments(
        self,
        batch_mean: np.ndarray,
        batch_var: np.ndarray,
        batch_count: int,
    ) -> None:
        delta     = batch_mean - self.mean
        tot_count = self.count + batch_count

        new_mean  = self.mean + delta * batch_count / tot_count
        m_a       = self.var * self.count
        m_b       = batch_var * batch_count
        m2        = m_a + m_b + delta ** 2 * self.count * batch_count / tot_count
        new_var   = m2 / tot_count

        self.mean  = new_mean
        self.var   = new_var
        self.count = tot_count

    @property
    def std(self) -> np.ndarray:
        return np.sqrt(self.var + 1e-8)


# ── Wrapper ───────────────────────────────────────────────────────────────────

class NormalizedEnv(gym.Wrapper):
    """Gymnasium wrapper applying observation and reward normalisation.

    Observations are scaled to approximate zero mean / unit variance
    using a running estimator that is updated at every step.  Rewards
    are optionally scaled by a running estimate of the return standard
    deviation (not the reward std), which is the correct quantity for
    stabilising value-function learning (Mnih et al., 2015).

    Args:
        env:              Base Gymnasium environment.
        normalize_obs:    Whether to normalise observations.
        normalize_reward: Whether to normalise rewards.
        clip_obs:         Symmetric clip range for normalised observations.
        clip_reward:      Symmetric clip range for normalised rewards.
        gamma:            Discount factor used in the return estimator.
    """

    def __init__(
        self,
        env: gym.Env,
        normalize_obs: bool = True,
        normalize_reward: bool = True,
        clip_obs: float = 10.0,
        clip_reward: float = 10.0,
        gamma: float = 0.99,
    ) -> None:
        super().__init__(env)
        self.normalize_obs    = normalize_obs
        self.normalize_reward = normalize_reward
        self.clip_obs         = clip_obs
        self.clip_reward      = clip_reward
        self.gamma            = gamma

        obs_shape = env.observation_space.shape
        self.obs_rms = RunningMeanStd(shape=obs_shape)
        self.ret_rms = RunningMeanStd(shape=())
        self._ret: float = 0.0  # Discounted return accumulator

    # ── Core Gymnasium API ────────────────────────────────────────────────

    def reset(self, **kwargs: Any) -> Tuple[np.ndarray, Dict[str, Any]]:
        obs, info = self.env.reset(**kwargs)
        self._ret = 0.0
        if self.normalize_obs:
            self.obs_rms.update(obs[np.newaxis])
            obs = self._normalize_obs(obs)
        return obs, info

    def step(
        self, action: np.ndarray
    ) -> Tuple[np.ndarray, float, bool, bool, Dict[str, Any]]:
        obs, reward, terminated, truncated, info = self.env.step(action)

        if self.normalize_obs:
            self.obs_rms.update(obs[np.newaxis])
            obs = self._normalize_obs(obs)

        if self.normalize_reward:
            self._ret = self._ret * self.gamma + reward
            self.ret_rms.update(np.array([[self._ret]]))
            reward = self._normalize_reward(reward)
            if terminated or truncated:
                self._ret = 0.0

        return obs, reward, terminated, truncated, info

    # ── Normalisation helpers ──────────────────────────────────────────────

    def _normalize_obs(self, obs: np.ndarray) -> np.ndarray:
        normalised = (obs - self.obs_rms.mean) / self.obs_rms.std
        return np.clip(normalised, -self.clip_obs, self.clip_obs).astype(np.float32)

    def _normalize_reward(self, reward: float) -> float:
        normalised = reward / self.ret_rms.std
        return float(np.clip(normalised, -self.clip_reward, self.clip_reward))

    # ── Serialisation (for sim-to-real transfer) ──────────────────────────

    def save_stats(self, path: str) -> None:
        """Serialise running normalisation statistics to a .npz file.

        Call this after training and ship the file alongside the policy
        weights when deploying to real hardware.
        """
        np.savez(
            path,
            obs_mean  = self.obs_rms.mean,
            obs_var   = self.obs_rms.var,
            obs_count = np.array([self.obs_rms.count]),
            ret_var   = self.ret_rms.var,
            ret_count = np.array([self.ret_rms.count]),
        )

    def load_stats(self, path: str) -> None:
        """Restore normalisation statistics from a .npz file.

        Use on the real-hardware environment *before* running the policy
        so that observations are pre-processed identically to simulation.
        """
        data = np.load(path)
        self.obs_rms.mean  = data["obs_mean"]
        self.obs_rms.var   = data["obs_var"]
        self.obs_rms.count = float(data["obs_count"][0])
        self.ret_rms.var   = data["ret_var"]
        self.ret_rms.count = float(data["ret_count"][0])


# ── Factory ───────────────────────────────────────────────────────────────────

def make_pendulum_env(
    normalize_obs: bool = True,
    normalize_reward: bool = True,
    render_mode: Optional[str] = None,
    seed: Optional[int] = None,
) -> NormalizedEnv:
    """Construct a normalised Pendulum-v1 environment.

    Args:
        normalize_obs:    Whether to normalise observations.
        normalize_reward: Whether to normalise rewards.
        render_mode:      Gymnasium render mode (``"human"`` or ``None``).
        seed:             Random seed (passed to the first ``reset`` call).

    Returns:
        A wrapped ``NormalizedEnv`` around Pendulum-v1.
    """
    env = gym.make("Pendulum-v1", render_mode=render_mode)
    if seed is not None:
        env.reset(seed=seed)
    return NormalizedEnv(env, normalize_obs=normalize_obs, normalize_reward=normalize_reward)
