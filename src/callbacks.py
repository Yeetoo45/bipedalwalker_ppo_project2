"""Callback do zapisywania krzywych uczenia podczas treningu."""

from __future__ import annotations

from pathlib import Path
from typing import Dict, List

import numpy as np
import pandas as pd
from stable_baselines3.common.callbacks import BaseCallback
from stable_baselines3.common.evaluation import evaluate_policy
from stable_baselines3.common.vec_env import VecEnv


class EvaluationCSVCallback(BaseCallback):
    """Okresowo ewaluuje agenta i zapisuje wyniki do CSV.

    Dzięki temu krzywe uczenia są liczone w ujednolicony sposób dla każdego
    zestawu hiperparametrów, architektury i seeda.
    """

    def __init__(
        self,
        eval_env: VecEnv,
        eval_freq: int,
        n_eval_episodes: int,
        csv_path: Path,
        metadata: Dict[str, object],
        verbose: int = 0,
    ) -> None:
        super().__init__(verbose=verbose)
        self.eval_env = eval_env
        self.eval_freq = eval_freq
        self.n_eval_episodes = n_eval_episodes
        self.csv_path = csv_path
        self.metadata = metadata
        self.rows: List[Dict[str, object]] = []

    def _on_step(self) -> bool:
        if self.n_calls % self.eval_freq != 0:
            return True

        episode_rewards, episode_lengths = evaluate_policy(
            self.model,
            self.eval_env,
            n_eval_episodes=self.n_eval_episodes,
            deterministic=False,
            return_episode_rewards=True,
            warn=False,
        )

        row = {
            **self.metadata,
            "timesteps": int(self.num_timesteps),
            "mean_reward": float(np.mean(episode_rewards)),
            "std_reward": float(np.std(episode_rewards)),
            "mean_episode_length": float(np.mean(episode_lengths)),
            "std_episode_length": float(np.std(episode_lengths)),
            "n_eval_episodes": self.n_eval_episodes,
        }
        self.rows.append(row)
        pd.DataFrame(self.rows).to_csv(self.csv_path, index=False)

        if self.verbose:
            print(
                f"[{self.metadata['run_name']}] steps={self.num_timesteps} "
                f"mean_reward={row['mean_reward']:.2f} std={row['std_reward']:.2f}"
            )
        return True
