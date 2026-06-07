"""Trening PPO dla wszystkich konfiguracji eksperymentu."""

from __future__ import annotations

import argparse
import time
from typing import Dict, List

import pandas as pd
import torch as th
from stable_baselines3 import PPO
from stable_baselines3.common.evaluation import evaluate_policy

from src.callbacks import EvaluationCSVCallback
from src.config import (
    LOGS_DIR,
    MODELS_DIR,
    N_EVAL_EPISODES_DURING_TRAINING,
    N_EVAL_EPISODES_FINAL,
    RESULTS_DIR,
    ensure_directories,
    experiment_grid,
)
from src.env_utils import make_vec_env, set_global_seed


def build_policy_kwargs(layers: List[int]) -> Dict[str, object]:
    """Buduje architekturę aktora i krytyka."""

    return {
        "activation_fn": th.nn.ReLU,
        "net_arch": {
            "pi": layers,
            "vf": layers,
        },
    }


def train_single_run(config: Dict[str, object]) -> Dict[str, object]:
    """Trenuje pojedynczą konfigurację: hiperparametry + architektura + seed."""

    ensure_directories()

    run_name = str(config["run_name"])
    hp = config["hparams"]
    arch = config["architecture"]
    seed = int(config["seed"])
    total_timesteps = int(config["total_timesteps"])
    eval_freq = int(config["eval_freq"])

    set_global_seed(seed)

    train_env = make_vec_env(seed=seed)
    eval_env = make_vec_env(seed=seed + 10_000)

    model_dir = MODELS_DIR / run_name
    log_dir = LOGS_DIR / run_name

    model_dir.mkdir(parents=True, exist_ok=True)
    log_dir.mkdir(parents=True, exist_ok=True)

    eval_csv_path = RESULTS_DIR / f"eval_{run_name}.csv"

    metadata = {
        "run_name": run_name,
        "hyperparameter_set": hp.name,
        "architecture": arch.name,
        "layers": str(arch.layers),
        "activation": arch.activation,
        "learning_rate": hp.learning_rate,
        "gamma": hp.gamma,
        "batch_size": hp.batch_size,
        "seed": seed,
    }

    callback = EvaluationCSVCallback(
        eval_env=eval_env,
        eval_freq=eval_freq,
        n_eval_episodes=N_EVAL_EPISODES_DURING_TRAINING,
        csv_path=eval_csv_path,
        metadata=metadata,
        verbose=1,
    )

    model = PPO(
        policy="MlpPolicy",
        env=train_env,

        learning_rate=hp.learning_rate,
        gamma=hp.gamma,
        batch_size=hp.batch_size,

        # Ważniejsze ustawienia PPO dla BipedalWalker
        n_steps=2048,
        gae_lambda=0.95,
        clip_range=0.2,
        ent_coef=0.01,
        vf_coef=0.5,
        max_grad_norm=0.5,

        policy_kwargs=build_policy_kwargs(arch.layers),
        seed=seed,
        verbose=1,
        tensorboard_log=str(log_dir),
        device="auto",
    )

    start = time.perf_counter()

    model.learn(
        total_timesteps=total_timesteps,
        callback=callback,
        progress_bar=True,
    )

    training_time_sec = time.perf_counter() - start

    model_path = model_dir / "final_model.zip"
    model.save(model_path)

    final_rewards, final_lengths = evaluate_policy(
        model,
        eval_env,
        n_eval_episodes=N_EVAL_EPISODES_FINAL,
        deterministic=True,
        return_episode_rewards=True,
        warn=False,
    )

    summary = {
        **metadata,
        "total_timesteps": total_timesteps,
        "training_time_sec": training_time_sec,
        "final_mean_reward": float(pd.Series(final_rewards).mean()),
        "final_std_reward": float(pd.Series(final_rewards).std(ddof=0)),
        "final_mean_episode_length": float(pd.Series(final_lengths).mean()),
        "model_path": str(model_path),
    }

    train_env.close()
    eval_env.close()

    return summary


def merge_eval_csvs() -> pd.DataFrame:
    """Scala cząstkowe pliki ewaluacji w jeden główny CSV."""

    paths = sorted(RESULTS_DIR.glob("eval_*.csv"))

    if not paths:
        return pd.DataFrame()

    df = pd.concat(
        [pd.read_csv(path) for path in paths],
        ignore_index=True,
    )

    df.to_csv(
        RESULTS_DIR / "training_eval_results.csv",
        index=False,
    )

    return df


def train_all(smoke_test: bool = False) -> pd.DataFrame:
    """Uruchamia cały grid eksperymentów."""

    ensure_directories()

    configs = experiment_grid(smoke_test=smoke_test)
    summaries = []

    for i, config in enumerate(configs, start=1):
        print(f"\n=== RUN {i}/{len(configs)}: {config['run_name']} ===")
        summaries.append(train_single_run(config))

    summary_df = pd.DataFrame(summaries)

    summary_df.to_csv(
        RESULTS_DIR / "final_model_scores.csv",
        index=False,
    )

    if not summary_df.empty:
        best = summary_df.sort_values(
            "final_mean_reward",
            ascending=False,
        ).head(1)

        best.to_csv(
            RESULTS_DIR / "best_model_summary.csv",
            index=False,
        )

    merge_eval_csvs()

    return summary_df


def main() -> None:
    parser = argparse.ArgumentParser()

    parser.add_argument(
        "--smoke-test",
        action="store_true",
        help="Uruchamia skrócony test techniczny.",
    )

    args = parser.parse_args()

    train_all(smoke_test=args.smoke_test)


if __name__ == "__main__":
    main()