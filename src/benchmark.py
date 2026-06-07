"""Pomiar czasu kroku środowiska i czasu epizodu."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import numpy as np
import pandas as pd
from stable_baselines3 import PPO

from src.config import RESULTS_DIR, ensure_directories
from src.env_utils import make_env


def benchmark_environment_step_time(seed: int = 777, n_steps: int = 5_000) -> dict:
    """Mierzy średni czas jednego kroku środowiska dla losowych akcji."""
    env = make_env(seed=seed)
    obs, _ = env.reset(seed=seed)

    start = time.perf_counter()
    for i in range(n_steps):
        action = env.action_space.sample()
        obs, _, done, truncated, _ = env.step(action)
        if done or truncated:
            obs, _ = env.reset(seed=seed + i + 1)
    elapsed = time.perf_counter() - start
    env.close()

    return {
        "metric": "environment_step_random_policy",
        "n_steps": n_steps,
        "total_time_sec": elapsed,
        "mean_step_time_sec": elapsed / n_steps,
    }


def benchmark_episode_time(model_path: Optional[Path] = None, seed: int = 888, n_episodes: int = 10) -> dict:
    """Mierzy średni czas epizodu.

    Jeśli podano model_path, używana jest polityka PPO. W przeciwnym razie akcje są losowe.
    """
    env = make_env(seed=seed)
    model = PPO.load(model_path) if model_path is not None and model_path.exists() else None

    episode_times = []
    episode_lengths = []
    episode_rewards = []

    for episode in range(n_episodes):
        obs, _ = env.reset(seed=seed + episode)
        done = False
        truncated = False
        reward_sum = 0.0
        steps = 0
        start = time.perf_counter()

        while not (done or truncated):
            if model is None:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=True)
            obs, reward, done, truncated, _ = env.step(action)
            reward_sum += float(reward)
            steps += 1

        episode_times.append(time.perf_counter() - start)
        episode_lengths.append(steps)
        episode_rewards.append(reward_sum)

    env.close()

    return {
        "metric": "episode_time_deterministic_model" if model is not None else "episode_time_random_policy",
        "n_episodes": n_episodes,
        "mean_episode_time_sec": float(np.mean(episode_times)),
        "std_episode_time_sec": float(np.std(episode_times)),
        "mean_episode_length": float(np.mean(episode_lengths)),
        "mean_episode_reward": float(np.mean(episode_rewards)),
    }


def run_benchmark(model_path: Optional[Path] = None) -> pd.DataFrame:
    ensure_directories()
    rows = [benchmark_environment_step_time(), benchmark_episode_time(model_path=model_path)]
    df = pd.DataFrame(rows)
    df.to_csv(RESULTS_DIR / "benchmark_timings.csv", index=False)
    print(df.to_string(index=False))
    return df


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--model-path", type=Path, default=None)
    args = parser.parse_args()
    run_benchmark(model_path=args.model_path)


if __name__ == "__main__":
    main()
