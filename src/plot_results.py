"""Generowanie wykresów wyników eksperymentu."""

from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from src.config import PLOTS_DIR, RESULTS_DIR, ensure_directories


def _require_csv(path: Path) -> pd.DataFrame:
    if not path.exists():
        raise FileNotFoundError(f"Brak pliku {path}. Najpierw uruchom trening.")
    return pd.read_csv(path)


def plot_learning_curves_by_hparams() -> None:
    """Krzywe uczenia: średnia i odchylenie standardowe po seedach dla hiperparametrów."""
    ensure_directories()
    df = _require_csv(RESULTS_DIR / "training_eval_results.csv")

    grouped = (
        df.groupby(["hyperparameter_set", "timesteps"], as_index=False)
        .agg(mean_reward=("mean_reward", "mean"), std_reward=("mean_reward", "std"))
        .fillna({"std_reward": 0.0})
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    for hp_name, sub in grouped.groupby("hyperparameter_set"):
        sub = sub.sort_values("timesteps")
        x = sub["timesteps"].to_numpy()
        y = sub["mean_reward"].to_numpy()
        std = sub["std_reward"].to_numpy()
        ax.plot(x, y, label=hp_name, linewidth=2)
        ax.fill_between(x, y - std, y + std, alpha=0.2)

    ax.set_title("Krzywe uczenia PPO — porównanie hiperparametrów")
    ax.set_xlabel("Liczba kroków czasowych")
    ax.set_ylabel("Wartość nagrody")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "learning_curves_by_hparams.png", dpi=200)
    plt.close(fig)


def plot_learning_curves_by_architecture() -> None:
    """Krzywe uczenia: średnia i odchylenie standardowe dla architektur A/B."""
    ensure_directories()
    df = _require_csv(RESULTS_DIR / "training_eval_results.csv")

    grouped = (
        df.groupby(["architecture", "timesteps"], as_index=False)
        .agg(mean_reward=("mean_reward", "mean"), std_reward=("mean_reward", "std"))
        .fillna({"std_reward": 0.0})
    )

    fig, ax = plt.subplots(figsize=(11, 6))
    for arch_name, sub in grouped.groupby("architecture"):
        sub = sub.sort_values("timesteps")
        x = sub["timesteps"].to_numpy()
        y = sub["mean_reward"].to_numpy()
        std = sub["std_reward"].to_numpy()
        ax.plot(x, y, label=arch_name, linewidth=2)
        ax.fill_between(x, y - std, y + std, alpha=0.2)

    ax.set_title("Krzywe uczenia PPO — porównanie architektur sieci")
    ax.set_xlabel("Liczba kroków czasowych")
    ax.set_ylabel("Wartość nagrody")
    ax.grid(True, alpha=0.3)
    ax.legend()
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "learning_curves_by_architecture.png", dpi=200)
    plt.close(fig)


def plot_final_scores() -> None:
    """Wykres końcowych wyników średnich dla każdej konfiguracji."""
    ensure_directories()
    df = _require_csv(RESULTS_DIR / "final_model_scores.csv")

    grouped = (
        df.groupby(["hyperparameter_set", "architecture"], as_index=False)
        .agg(mean_final_reward=("final_mean_reward", "mean"), std_final_reward=("final_mean_reward", "std"))
        .fillna({"std_final_reward": 0.0})
    )
    grouped["config"] = grouped["hyperparameter_set"] + "\n" + grouped["architecture"]
    grouped = grouped.sort_values("mean_final_reward", ascending=False)

    fig, ax = plt.subplots(figsize=(13, 7))
    x = np.arange(len(grouped))
    ax.bar(x, grouped["mean_final_reward"], yerr=grouped["std_final_reward"], capsize=5)
    ax.set_title("Końcowe wyniki PPO dla konfiguracji hiperparametrów i architektur")
    ax.set_xlabel("Konfiguracja")
    ax.set_ylabel("Średnia nagroda końcowa")
    ax.set_xticks(x)
    ax.set_xticklabels(grouped["config"], rotation=35, ha="right")
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / "final_scores_comparison.png", dpi=200)
    plt.close(fig)


def generate_all_plots() -> None:
    plot_learning_curves_by_hparams()
    plot_learning_curves_by_architecture()
    plot_final_scores()
    print(f"Wykresy zapisano w: {PLOTS_DIR}")


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.parse_args()
    generate_all_plots()


if __name__ == "__main__":
    main()
