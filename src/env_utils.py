"""Narzędzia do tworzenia środowiska Gymnasium."""

from __future__ import annotations

import random
from typing import Optional

import gymnasium as gym
import numpy as np
import torch as th
from stable_baselines3.common.monitor import Monitor
from stable_baselines3.common.vec_env import DummyVecEnv, VecEnv

from src.config import ENV_ID


class ForwardProgressRewardWrapper(gym.Wrapper):
    """
    Wrapper przeciwko strategii: "stoję w miejscu i nie ginę".

    Dodaje:
    - małą nagrodę za ruch do przodu,
    - karę za brak postępu,
    - lekką karę za cofanie się.
    """

    def __init__(
        self,
        env: gym.Env,
        min_progress: float = 0.003,
        idle_penalty: float = 0.05,
        forward_bonus: float = 1.0,
        backward_penalty: float = 0.10,
    ):
        super().__init__(env)
        self.min_progress = min_progress
        self.idle_penalty = idle_penalty
        self.forward_bonus = forward_bonus
        self.backward_penalty = backward_penalty
        self.previous_x = None

    def reset(self, **kwargs):
        obs, info = self.env.reset(**kwargs)
        self.previous_x = float(self.env.unwrapped.hull.position.x)
        return obs, info

    def step(self, action):
        obs, reward, terminated, truncated, info = self.env.step(action)

        current_x = float(self.env.unwrapped.hull.position.x)
        progress = current_x - self.previous_x
        self.previous_x = current_x

        if progress > self.min_progress:
            reward += self.forward_bonus * progress
        elif progress < 0:
            reward -= self.backward_penalty
        else:
            reward -= self.idle_penalty

        info["custom_progress"] = progress

        return obs, reward, terminated, truncated, info


def set_global_seed(seed: int) -> None:
    """Ustawia seedy w Pythonie, NumPy i PyTorch."""
    random.seed(seed)
    np.random.seed(seed)
    th.manual_seed(seed)

    if th.cuda.is_available():
        th.cuda.manual_seed_all(seed)


def make_env(
    seed: int,
    render_mode: Optional[str] = None,
    use_progress_reward: bool = True,
) -> gym.Env:
    """Tworzy pojedyncze środowisko BipedalWalker-v3."""

    env = gym.make(ENV_ID, render_mode=render_mode)

    if use_progress_reward:
        env = ForwardProgressRewardWrapper(env)

    env.reset(seed=seed)
    env.action_space.seed(seed)
    env.observation_space.seed(seed)

    return Monitor(env)


def make_vec_env(seed: int) -> VecEnv:
    """Tworzy wektorowe środowisko wymagane przez stable-baselines3."""
    return DummyVecEnv([lambda: make_env(seed=seed)])


def describe_spaces() -> dict:
    """Zwraca opis przestrzeni obserwacji i akcji środowiska."""
    env = gym.make(ENV_ID)

    info = {
        "observation_space": str(env.observation_space),
        "action_space": str(env.action_space),
        "observation_shape": getattr(env.observation_space, "shape", None),
        "action_shape": getattr(env.action_space, "shape", None),
        "action_low": getattr(env.action_space, "low", None),
        "action_high": getattr(env.action_space, "high", None),
    }

    env.close()
    return info