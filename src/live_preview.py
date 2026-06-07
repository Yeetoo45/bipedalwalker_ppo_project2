"""Live preview najlepszego agenta PPO w BipedalWalker-v3."""

from __future__ import annotations

import argparse
import time
from pathlib import Path
from typing import Optional

import gymnasium as gym
import pandas as pd
from stable_baselines3 import PPO

from src.config import ENV_ID, RESULTS_DIR


def find_best_model_path() -> Path:
    summary_path = RESULTS_DIR / "best_model_summary.csv"

    if not summary_path.exists():
        raise FileNotFoundError(
            "Nie znaleziono results/best_model_summary.csv. "
            "Najpierw uruchom trening."
        )

    df = pd.read_csv(summary_path)
    return Path(df.iloc[0]["model_path"])


def live_preview(
    model_path: Optional[Path] = None,
    episodes: int = 20,
    deterministic: bool = True,
    slow_motion: float = 0.02,
    pause_after_episode: float = 2.0,
    random_agent: bool = False,
) -> None:
    if model_path is None and not random_agent:
        model_path = find_best_model_path()

    env = gym.make(ENV_ID, render_mode="human")

    model = None
    if not random_agent:
        print(f"\nŁaduję model:\n{model_path}\n")
        model = PPO.load(model_path)

    print("START LIVE PREVIEW")
    print("Zamknij okno albo Ctrl+C, żeby przerwać.\n")

    for episode in range(1, episodes + 1):
        obs, _ = env.reset()

        done = False
        truncated = False

        episode_reward = 0.0
        episode_length = 0
        last_x = float(env.unwrapped.hull.position.x)

        print(f"\n=== EPIZOD {episode}/{episodes} ===")

        while not (done or truncated):
            if random_agent:
                action = env.action_space.sample()
            else:
                action, _ = model.predict(obs, deterministic=deterministic)

            obs, reward, done, truncated, _ = env.step(action)

            current_x = float(env.unwrapped.hull.position.x)
            progress = current_x - last_x
            last_x = current_x

            episode_reward += float(reward)
            episode_length += 1

            if episode_length % 25 == 0:
                print(
                    f"krok={episode_length:4d} | "
                    f"reward={episode_reward:8.2f} | "
                    f"x={current_x:7.2f} | "
                    f"dx={progress:7.4f}"
                )

            if slow_motion > 0:
                time.sleep(slow_motion)

        print(
            f"KONIEC EPIZODU | "
            f"reward={episode_reward:.2f} | "
            f"długość={episode_length} | "
            f"pozycja_x={last_x:.2f}"
        )

        time.sleep(pause_after_episode)

    env.close()


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--model-path",
        type=Path,
        default=None,
        help="Ścieżka do konkretnego modelu .zip"
    )

    parser.add_argument(
        "--episodes",
        type=int,
        default=20,
        help="Liczba epizodów do pokazania"
    )

    parser.add_argument(
        "--stochastic",
        action="store_true",
        help="Używa losowego próbkowania akcji z polityki"
    )

    parser.add_argument(
        "--slow-motion",
        type=float,
        default=0.02,
        help="Opóźnienie po każdym kroku, np. 0.02 albo 0.05"
    )

    parser.add_argument(
        "--pause-after-episode",
        type=float,
        default=2.0,
        help="Pauza po zakończeniu epizodu"
    )

    parser.add_argument(
        "--random-agent",
        action="store_true",
        help="Pokazuje całkowicie losowego agenta dla porównania"
    )

    args = parser.parse_args()

    live_preview(
        model_path=args.model_path,
        episodes=args.episodes,
        deterministic=not args.stochastic,
        slow_motion=args.slow_motion,
        pause_after_episode=args.pause_after_episode,
        random_agent=args.random_agent,
    )


if __name__ == "__main__":
    main()