"""Rysowanie prostych schematów architektur MLP."""

from __future__ import annotations

import matplotlib.pyplot as plt

from src.config import ARCHITECTURES, PLOTS_DIR, ensure_directories


def draw_architecture(name: str, layers: list[int]) -> None:
    """Tworzy schemat architektury aktora/krytyka PPO.

    BipedalWalker-v3 ma 24 obserwacje i 4 ciągłe akcje, dlatego schemat pokazuje:
    wejście 24 -> warstwy ukryte -> wyjście aktora 4 oraz wyjście krytyka 1.
    """
    ensure_directories()
    fig, ax = plt.subplots(figsize=(12, 5))
    ax.axis("off")

    boxes = ["Input\n24 obserwacje"] + [f"Hidden\n{n} neuronów\nReLU" for n in layers]
    boxes += ["Actor head\n4 akcje ciągłe", "Critic head\nV(s)"]

    x_positions = [0.08, 0.30, 0.52, 0.76, 0.76]
    y_positions = [0.5, 0.5, 0.5, 0.68, 0.32]

    for text, x, y in zip(boxes, x_positions, y_positions):
        ax.text(
            x,
            y,
            text,
            ha="center",
            va="center",
            fontsize=11,
            bbox=dict(boxstyle="round,pad=0.5", fc="white", ec="black", lw=1.5),
            transform=ax.transAxes,
        )

    arrows = [
        ((0.16, 0.5), (0.235, 0.5)),
        ((0.38, 0.5), (0.455, 0.5)),
        ((0.60, 0.5), (0.705, 0.65)),
        ((0.60, 0.5), (0.705, 0.35)),
    ]
    for start, end in arrows:
        ax.annotate(
            "",
            xy=end,
            xytext=start,
            xycoords="axes fraction",
            arrowprops=dict(arrowstyle="->", lw=1.8),
        )

    ax.set_title(f"Schemat architektury {name}: MLP {layers} + ReLU", fontsize=14)
    fig.tight_layout()
    fig.savefig(PLOTS_DIR / f"architecture_{name[0]}.png", dpi=200)
    plt.close(fig)


def generate_architecture_diagrams() -> None:
    for arch in ARCHITECTURES:
        draw_architecture(arch.name, arch.layers)
    print(f"Schematy zapisano w: {PLOTS_DIR}")


if __name__ == "__main__":
    generate_architecture_diagrams()
