"""Jeden skrypt uruchamiający cały projekt od treningu do raportowych wyników."""

from __future__ import annotations

import argparse
from pathlib import Path

import pandas as pd

from src.benchmark import run_benchmark
from src.evaluate import evaluate_model
from src.make_architecture_diagrams import generate_architecture_diagrams
from src.plot_results import generate_all_plots
from src.train import train_all
from src.config import RESULTS_DIR


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke-test", action="store_true", help="Skrócony test techniczny projektu.")
    parser.add_argument("--skip-video", action="store_true", help="Nie zapisuje wideo deterministycznej symulacji.")
    args = parser.parse_args()

    print("1/5 Trening modeli...")
    summary_df = train_all(smoke_test=args.smoke_test)

    print("2/5 Generowanie wykresów...")
    generate_all_plots()

    print("3/5 Generowanie schematów architektur...")
    generate_architecture_diagrams()

    print("4/5 Ewaluacja deterministyczna najlepszego modelu...")
    record_video = not args.skip_video
    # W smoke teście wideo bywa problematyczne na niektórych maszynach, ale zostawiamy możliwość.
    evaluate_model(n_episodes=3 if args.smoke_test else 10, record_video=record_video)

    print("5/5 Benchmark czasów środowiska i epizodu...")
    best_path = Path(pd.read_csv(RESULTS_DIR / "best_model_summary.csv").iloc[0]["model_path"])
    run_benchmark(model_path=best_path)

    print("Gotowe. Wyniki są w folderach results/, plots/, models/ i videos/.")


if __name__ == "__main__":
    main()
