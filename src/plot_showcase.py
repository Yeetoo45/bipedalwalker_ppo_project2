"""Rysowanie krzywej uczenia showcase PPO."""

from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


RESULTS_DIR = Path("results")
PLOTS_DIR = Path("plots")

PLOTS_DIR.mkdir(exist_ok=True)


def main():
    csv_files = sorted(RESULTS_DIR.glob("eval_*.csv"))

    if not csv_files:
        print("Nie znaleziono eval_*.csv")
        return

    df = pd.concat(
        [pd.read_csv(f) for f in csv_files],
        ignore_index=True
    )

    if "timesteps" not in df.columns:
        print("Brak kolumny 'timesteps'")
        print(df.columns)
        return

    grouped = (
        df.groupby("timesteps")["mean_reward"]
        .agg(["mean", "std"])
        .reset_index()
    )

    plt.figure(figsize=(10, 6))

    plt.plot(
        grouped["timesteps"],
        grouped["mean"],
        label="Średnia nagroda"
    )

    plt.fill_between(
        grouped["timesteps"],
        grouped["mean"] - grouped["std"],
        grouped["mean"] + grouped["std"],
        alpha=0.3,
        label="Odchylenie standardowe"
    )

    plt.xlabel("Liczba kroków czasowych")
    plt.ylabel("Nagroda")
    plt.title("Krzywa uczenia PPO — BipedalWalker-v3")
    plt.legend()
    plt.grid(True)

    out_path = PLOTS_DIR / "learning_curve_showcase.png"

    plt.savefig(out_path, dpi=300)
    plt.close()

    print(f"Zapisano wykres:\n{out_path}")


if __name__ == "__main__":
    main()