"""Gymnasium wrapper around EdgeNetEnv for PPO training."""
import gymnasium as gym
import numpy as np
from gymnasium import spaces

from .env import EdgeNetEnv
from .plans import PLANS


class GymEdgeNet(gym.Env):
    """Discrete plan-index action, obs['vec'] observation."""

    def __init__(self, cfg, load="nominal", change=None):
        self._rng = np.random.default_rng(cfg["seed"])
        self.env = EdgeNetEnv(cfg, load=load, change=change, seed=cfg["seed"])
        n = len(self.env.reset()["vec"])
        self.action_space = spaces.Discrete(len(PLANS))
        self.observation_space = spaces.Box(-np.inf, np.inf, (n,), np.float32)

    def reset(self, *, seed=None, options=None):
        """Start a new episode; a fresh episode seed is drawn when seed is None."""
        super().reset(seed=seed)
        if seed is not None:
            self._rng = np.random.default_rng(seed)
        obs = self.env.reset(seed=int(self._rng.integers(2**31 - 1)))
        return np.asarray(obs["vec"], np.float32), {}

    def step(self, action):
        """Apply plan index `action`."""
        obs, r, done, info = self.env.step(int(action))
        return np.asarray(obs["vec"], np.float32), float(r), bool(done), False, info
