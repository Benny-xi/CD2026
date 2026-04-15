from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot concept-heldout split analysis figures from the process_data-compatible output directory."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/assist-09/concept_heldout_process_data",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)

    split_summary = json.loads((input_dir / "split_summary.json").read_text(encoding="utf-8"))
    heldout_analysis = json.loads((input_dir / "heldout_analysis.json").read_text(encoding="utf-8"))
    student_partition = pd.read_csv(input_dir / "student_concept_partition.csv")

    fig, ax = plt.subplots(figsize=(7, 4.5))
    split_names = ["train", "val", "test", "mixed"]
    split_counts = [
        split_summary["train_count"],
        split_summary["val_count"],
        split_summary["test_count"],
        split_summary["mixed_count"],
    ]
    bars = ax.bar(split_names, split_counts, color="#4C78A8")
    ax.set_title("Interaction Count by Split")
    ax.set_xlabel("Split")
    ax.set_ylabel("Interaction Count")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, split_counts):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(input_dir / "split_interaction_count_bar.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    status_counts = heldout_analysis["test_seen_status_counts"]
    names = ["SeenOnly", "PartiallyUnseen", "FullyUnseen"]
    values = [status_counts.get(name, 0) for name in names]
    bars = ax.bar(names, values, color="#D55E00")
    ax.set_title("Test Seen Status Count")
    ax.set_xlabel("Seen Status")
    ax.set_ylabel("Sample Count")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    for bar, value in zip(bars, values):
        ax.text(bar.get_x() + bar.get_width() / 2, value, f"{value}", ha="center", va="bottom", fontsize=9)
    fig.tight_layout()
    fig.savefig(input_dir / "test_seen_status_bar.png", dpi=200)
    plt.close(fig)

    fig, ax = plt.subplots(figsize=(7, 4.5))
    heldout_concepts = student_partition["val_concept_count"] + student_partition["test_concept_count"]
    ax.hist(heldout_concepts, bins=20, color="#4C78A8", edgecolor="white")
    ax.set_title("Heldout Concept Count Per Student")
    ax.set_xlabel("Heldout Concept Count")
    ax.set_ylabel("Student Count")
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)
    fig.tight_layout()
    fig.savefig(input_dir / "heldout_concept_count_distribution.png", dpi=200)
    plt.close(fig)

    print(f"Saved plots under {input_dir}")


if __name__ == "__main__":
    main()
