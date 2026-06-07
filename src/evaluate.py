"""Deterministyczna ewaluacja najlepszego modelu + live rendering + zapis wideo."""

from __future__ import annotations

import argparse
import glob
import shutil
from pathlib import Path
from typing import Optional

import gymnasium as gym
import numpy as np
import pandas as pd
from gymnasium.wrappers import RecordVideo
from stable_baselines3 import PPO

from src.config import ENV_ID, RESULTS_DIR, VIDEOS_DIR, ensure_directories
from src.env_utils import make_env


def find_best_model_path() -> Path:
    """Odczytuje ścieżkę najlepszego modelu z CSV."""
    summary_path = RESULTS_DIR / "best_model_summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(
            "Brak results/best_model_summary.csv. Najpierw uruchom trening."
        )

    df = pd.read_csv(summary_path)

    return Path(df.iloc[0]["model_path"])


def evaluate_model(
    model_path: Optional[Path] = None,
    n_episodes: int = 5,
    deterministic: bool = True,
    record_video: bool = False,
    render: bool = False,
    seed: int = 12345,
) -> pd.DataFrame:
    """
    Ewaluuje model PPO.

    Tryby:
    - render=True        -> pokazuje robota live
    - record_video=True  -> zapisuje MP4
    - oba False          -> zwykła ewaluacja bez grafiki
    """

    ensure_directories()

    if model_path is None:
        model_path = find_best_model_path()

    print(f"\nLoading model:\n{model_path}\n")

    # =========================
    # Tworzenie środowiska
    # =========================

    if render:
        env = gym.make(ENV_ID, render_mode="human")

    elif record_video:

        video_dir = VIDEOS_DIR / "best_agent"

        if video_dir.exists():
            shutil.rmtree(video_dir)

        video_dir.mkdir(parents=True, exist_ok=True)

        env = gym.make(ENV_ID, render_mode="rgb_array")

        env = RecordVideo(
            env,
            video_folder=str(video_dir),
            episode_trigger=lambda episode_id: True,
            name_prefix="ppo_bipedalwalker_best",
        )

    else:
        env = make_env(seed=seed)

    # =========================
    # Ładowanie modelu
    # =========================

    model = PPO.load(model_path)

    rows = []

    # =========================
    # Pętla ewaluacji
    # =========================

    for episode in range(n_episodes):

        obs, _ = env.reset(seed=seed + episode)

        done = False
        truncated = False

        episode_reward = 0.0
        episode_length = 0

        print(f"\n=== EPISODE {episode + 1}/{n_episodes} ===")

        while not (done or truncated):

            action, _ = model.predict(
                obs,
                deterministic=deterministic
            )

            obs, reward, done, truncated, _ = env.step(action)

            episode_reward += float(reward)
            episode_length += 1

        print(
            f"Reward: {episode_reward:.2f} | "
            f"Length: {episode_length}"
        )

        rows.append(
            {
                "model_path": str(model_path),
                "episode": episode,
                "deterministic": deterministic,
                "episode_reward": episode_reward,
                "episode_length": episode_length,
            }
        )

    env.close()

    # =========================
    # Zapis wyników
    # =========================

    df = pd.DataFrame(rows)

    df.to_csv(
        RESULTS_DIR / "deterministic_evaluation.csv",
        index=False
    )

    summary = pd.DataFrame(
        [
            {
                "model_path": str(model_path),
                "n_episodes": n_episodes,
                "deterministic": deterministic,
                "mean_reward": float(np.mean(df["episode_reward"])),
                "std_reward": float(np.std(df["episode_reward"])),
                "mean_episode_length": float(np.mean(df["episode_length"])),
            }
        ]
    )

    summary.to_csv(
        RESULTS_DIR / "deterministic_evaluation_summary.csv",
        index=False
    )

    # =========================
    # Informacja o MP4
    # =========================

    videos = sorted(
        glob.glob(
            str(VIDEOS_DIR / "best_agent" / "*.mp4")
        )
    )

    if videos:

        print("\nSaved videos:")

        for video in videos:
            print(video)

    print("\n===== SUMMARY =====\n")
    print(summary.to_string(index=False))

    return df


def main() -> None:

    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        type=Path,
        default=None
    )

    parser.add_argument(
        "--n-episodes",
        type=int,
        default=5
    )

    parser.add_argument(
        "--record-video",
        action="store_true",
        help="Zapisuje MP4"
    )

    parser.add_argument(
        "--render",
        action="store_true",
        help="Pokazuje robota live"
    )

    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Używa niedeterministycznej polityki"
    )

    args = parser.parse_args()

    evaluate_model(
        model_path=args.model_path,
        n_episodes=args.n_episodes,
        deterministic=not args.stochastic,
        record_video=args.record_video,
        render=args.render,
    )


if __name__ == "__main__":
    main()