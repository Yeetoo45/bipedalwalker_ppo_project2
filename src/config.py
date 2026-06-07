"""Konfiguracja eksperymentu PPO dla BipedalWalker-v3.

Ten plik trzyma wszystkie parametry w jednym miejscu, żeby eksperyment był
powtarzalny i łatwy do modyfikacji.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List


PROJECT_ROOT = Path(__file__).resolve().parents[1]
MODELS_DIR = PROJECT_ROOT / "models"
PLOTS_DIR = PROJECT_ROOT / "plots"
LOGS_DIR = PROJECT_ROOT / "logs"
RESULTS_DIR = PROJECT_ROOT / "results"
VIDEOS_DIR = PROJECT_ROOT / "videos"

ENV_ID = "BipedalWalker-v3"
ALGORITHM_NAME = "PPO"

# FINAL EXPERIMENT:
# 1 zestaw hiperparametrów × 2 architektury × 3 seedy × 200 000 kroków
# = 1 200 000 kroków środowiska.
TOTAL_TIMESTEPS = 200_000

N_SEEDS = 3
SEEDS = [100, 101, 102]

# Co ile kroków zapisujemy punkt krzywej uczenia przez ewaluację agenta.
EVAL_FREQ = 5_000
N_EVAL_EPISODES_DURING_TRAINING = 5
N_EVAL_EPISODES_FINAL = 10


@dataclass(frozen=True)
class HyperparameterSet:
    name: str
    learning_rate: float
    gamma: float
    batch_size: int


@dataclass(frozen=True)
class ArchitectureConfig:
    name: str
    layers: List[int]
    activation: str = "ReLU"


# Zostawiamy najlepszy i najbardziej klasyczny zestaw PPO.
HYPERPARAMETER_SETS: List[HyperparameterSet] = [
    HyperparameterSet(
        name="H1_lr3e-4_g099_bs64",
        learning_rate=0.0003,
        gamma=0.99,
        batch_size=64,
    ),
]

ARCHITECTURES: List[ArchitectureConfig] = [
    ArchitectureConfig(name="A_MLP_64_64", layers=[64, 64]),
    ArchitectureConfig(name="B_MLP_256_256", layers=[256, 256]),
]


def ensure_directories() -> None:
    """Tworzy katalogi wynikowe, jeżeli jeszcze nie istnieją."""
    for directory in [MODELS_DIR, PLOTS_DIR, LOGS_DIR, RESULTS_DIR, VIDEOS_DIR]:
        directory.mkdir(parents=True, exist_ok=True)


def experiment_grid(smoke_test: bool = False) -> List[Dict[str, object]]:
    """Zwraca listę konfiguracji eksperymentu.

    smoke_test=True zmniejsza liczbę treningów i liczbę kroków, żeby szybko
    sprawdzić, czy projekt działa technicznie.
    """
    seeds = [SEEDS[0]] if smoke_test else SEEDS
    hparams = HYPERPARAMETER_SETS[:1] if smoke_test else HYPERPARAMETER_SETS
    architectures = ARCHITECTURES[:1] if smoke_test else ARCHITECTURES

    timesteps = 2_000 if smoke_test else TOTAL_TIMESTEPS
    eval_freq = 500 if smoke_test else EVAL_FREQ

    configs: List[Dict[str, object]] = []

    for hp in hparams:
        for arch in architectures:
            for seed in seeds:
                run_name = f"{hp.name}__{arch.name}__seed{seed}"

                configs.append(
                    {
                        "run_name": run_name,
                        "hparams": hp,
                        "architecture": arch,
                        "seed": seed,
                        "total_timesteps": timesteps,
                        "eval_freq": eval_freq,
                    }
                )

    return configs
