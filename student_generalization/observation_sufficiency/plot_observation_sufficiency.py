from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot observation sufficiency experiment outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="outputs/assist-09/observation_sufficiency",
    )
    return parser.parse_args()


def plot_b1_heatmaps(input_dir: Path) -> None:
    b1 = pd.read_csv(input_dir / "b1_group_metrics.csv")
    b1[["depth_group", "breadth_group"]] = b1["group"].str.split("-", expand=True)
    depth_order = ["LowDepth", "HighDepth"]
    breadth_order = ["LowBreadth", "MidBreadth", "HighBreadth"]

    auc_mat = (
        b1.pivot(index="depth_group", columns="breadth_group", values="auc")
        .reindex(index=depth_order, columns=breadth_order)
    )
    acc_mat = (
        b1.pivot(index="depth_group", columns="breadth_group", values="acc")
        .reindex(index=depth_order, columns=breadth_order)
    )

    for name, matrix, title in [
        ("b1_auc_heatmap.png", auc_mat, "B1 AUC Heatmap"),
        ("b1_acc_heatmap.png", acc_mat, "B1 ACC Heatmap"),
    ]:
        fig, ax = plt.subplots(figsize=(6, 4))
        image = ax.imshow(matrix.values, cmap="YlOrRd", aspect="auto")
        ax.set_xticks(range(len(matrix.columns)), matrix.columns.tolist())
        ax.set_yticks(range(len(matrix.index)), matrix.index.tolist())
        ax.set_xlabel("Breadth Group")
        ax.set_ylabel("Depth Group")
        ax.set_title(title)
        for i in range(matrix.shape[0]):
            for j in range(matrix.shape[1]):
                value = matrix.iloc[i, j]
                ax.text(j, i, f"{value:.3f}", ha="center", va="center", color="black")
        fig.colorbar(image, ax=ax)
        fig.tight_layout()
        fig.savefig(input_dir / name, dpi=200)
        plt.close(fig)


def plot_b2_bar(input_dir: Path) -> None:
    b2 = pd.read_csv(input_dir / "b2_group_metrics.csv")
    order = ["LowDPC", "MidDPC", "HighDPC"]
    b2["group"] = pd.Categorical(b2["group"], categories=order, ordered=True)
    b2 = b2.sort_values("group")

    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = list(range(len(b2)))
    width = 0.34

    auc_bars = ax.bar([i - width / 2 for i in x], b2["auc"], width=width, color="#4C78A8", label="AUC")
    acc_bars = ax.bar([i + width / 2 for i in x], b2["acc"], width=width, color="#D55E00", label="ACC")

    ax.set_xticks(x, b2["group"].astype(str).tolist())
    ax.set_xlabel("Depth-Per-Concept Group")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0.6, 0.8)
    ax.set_title("B2 Depth-Per-Concept Group Performance")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()

    for bar, value in zip(auc_bars, b2["auc"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.002,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )
    for bar, value in zip(acc_bars, b2["acc"]):
        ax.text(
            bar.get_x() + bar.get_width() / 2,
            value + 0.002,
            f"{value:.3f}",
            ha="center",
            va="bottom",
            fontsize=9,
        )

    fig.tight_layout()
    fig.savefig(input_dir / "b2_group_bar.png", dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    input_dir.mkdir(parents=True, exist_ok=True)

    plot_b1_heatmaps(input_dir)
    plot_b2_bar(input_dir)
    print(f"Saved plots under {input_dir}")


if __name__ == "__main__":
    main()
