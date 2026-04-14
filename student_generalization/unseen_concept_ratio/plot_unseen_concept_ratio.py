from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot unseen concept ratio experiment outputs."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="outputs/assist-09/unseen_concept_ratio",
    )
    return parser.parse_args()


def plot_metric_bars(frame: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    x = list(range(len(frame)))
    width = 0.34
    auc_bars = ax.bar([i - width / 2 for i in x], frame["auc"], width=width, label="AUC", color="#4C78A8")
    acc_bars = ax.bar([i + width / 2 for i in x], frame["acc"], width=width, label="ACC", color="#D55E00")
    ax.set_xticks(x, frame["group"].tolist())
    ax.set_xlabel("Group")
    ax.set_ylabel("Metric Value")
    ax.set_ylim(0.5, 0.9)
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    ax.legend()
    for bars, values in [(auc_bars, frame["auc"]), (acc_bars, frame["acc"])]:
        for bar, value in zip(bars, values):
            ax.text(bar.get_x() + bar.get_width() / 2, value + 0.005, f"{value:.3f}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def plot_sample_count_bars(frame: pd.DataFrame, output_path: Path, title: str) -> None:
    fig, ax = plt.subplots(figsize=(8, 4.8))
    bars = ax.bar(frame["group"], frame["sample_count"], color="#4C78A8")
    ax.set_xlabel("Group")
    ax.set_ylabel("Sample Count")
    ax.set_title(title)
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, frame["sample_count"]):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{int(value)}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    plt.close(fig)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    main_metrics = pd.read_csv(input_dir / "c1_group_metrics.csv")
    single_metrics = pd.read_csv(input_dir / "c1_single_concept_group_metrics.csv")

    order = ["SeenOnly", "PartiallyUnseen", "FullyUnseen"]
    for frame in [main_metrics, single_metrics]:
        frame["group"] = pd.Categorical(frame["group"], categories=order, ordered=True)
        frame.sort_values("group", inplace=True)

    plot_metric_bars(main_metrics, input_dir / "c1_auc_acc_bar.png", "C1 Unseen Concept Ratio Performance")
    plot_sample_count_bars(main_metrics, input_dir / "c1_sample_count_bar.png", "C1 Sample Count By Group")
    plot_metric_bars(
        single_metrics,
        input_dir / "c1_single_concept_auc_acc_bar.png",
        "C1 Single-Concept Performance",
    )
    plot_sample_count_bars(
        single_metrics,
        input_dir / "c1_single_concept_sample_count_bar.png",
        "C1 Single-Concept Sample Count By Group",
    )
    print(f"Saved plots under {input_dir}")


if __name__ == "__main__":
    main()
