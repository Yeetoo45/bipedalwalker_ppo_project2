"""Trening jednego mocniejszego modelu PPO do ładnego live preview."""

from __future__ import annotations

from pathlib import Path

import gymnasium as gym
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.callbacks import CheckpointCallback
from stable_baselines3.common.monitor import Monitor

from src.config import ENV_ID, MODELS_DIR, LOGS_DIR, ensure_directories


def main() -> None:
    ensure_directories()

    model_dir = MODELS_DIR / "showcase"
    log_dir = LOGS_DIR / "showcase"

    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    env = gym.make(ENV_ID)
    env = Monitor(env)

    checkpoint_callback = CheckpointCallback(
        save_freq=100_000,
        save_path=str(model_dir),
        name_prefix="ppo_showcase_checkpoint",
    )

    policy_kwargs = {
        "activation_fn": th.nn.ReLU,
        "net_arch": {
            "pi": [256, 256],
            "vf": [256, 256],
        },
    }

    model = PPO(
        policy="MlpPolicy",
        env=env,
        learning_rate=3e-4,
        gamma=0.99,
        batch_size=64,
        n_steps=2048,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,
        policy_kwargs=policy_kwargs,
        verbose=1,
        tensorboard_log=str(log_dir),
        seed=123,
        device="auto",
    )

    model.learn(
        total_timesteps=240000,
        callback=checkpoint_callback,
        progress_bar=True,
    )

    final_path = model_dir / "final_model.zip"
    model.save(final_path)

    env.close()

    print(f"\nZapisano model do:\n{final_path}")


if __name__ == "__main__":
    main()