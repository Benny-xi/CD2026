from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.ticker import PercentFormatter

from neuralcd.data import parse_cpt_seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot the distribution of student train concept coverage rate."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/assist-09/student_generalization",
    )
    return parser.parse_args()


def extract_concept_union(frame: pd.DataFrame) -> set[int]:
    concepts: set[int] = set()
    for value in frame["cpt_seq"]:
        concepts.update(parse_cpt_seq(value))
    return concepts


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = pd.read_csv(data_dir / "train.csv")
    valid_frame = pd.read_csv(data_dir / "valid.csv")
    test_frame = pd.read_csv(data_dir / "test.csv")

    total_concepts = (
        extract_concept_union(train_frame)
        | extract_concept_union(valid_frame)
        | extract_concept_union(test_frame)
    )
    total_concept_count = len(total_concepts)

    train_frame = train_frame.copy()
    train_frame["cpt_list"] = train_frame["cpt_seq"].map(parse_cpt_seq)
    coverage = (
        train_frame.groupby("stu_id")["cpt_list"]
        .apply(lambda rows: len(set(concept for seq in rows for concept in seq)))
        .reset_index(name="train_unique_concept_coverage")
    )
    coverage["train_concept_coverage_rate"] = (
        coverage["train_unique_concept_coverage"] / total_concept_count
    )

    coverage_rates = coverage["train_concept_coverage_rate"].sort_values().to_numpy()

    fig, ax = plt.subplots(figsize=(8, 5))
    ax.hist(
        coverage_rates,
        bins=30,
        edgecolor="white",
        color="#4C78A8",
        alpha=0.85,
        label="Histogram",
    )
    ax.set_xlabel("Student Train Concept Coverage Rate")
    ax.set_ylabel("Student Count", color="#1f1f1f")
    ax.set_title("Distribution of Student Train Concept Coverage Rate on ASSIST-09")
    ax.xaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))
    ax.grid(True, axis="y", linestyle="--", alpha=0.35)

    ax2 = ax.twinx()
    cdf_y = [(idx + 1) / len(coverage_rates) for idx in range(len(coverage_rates))]
    ax2.plot(coverage_rates, cdf_y, color="#D55E00", linewidth=2.2, label="CDF")
    ax2.set_ylabel("Cumulative Proportion", color="#D55E00")
    ax2.yaxis.set_major_formatter(PercentFormatter(xmax=1.0, decimals=0))

    lines_1, labels_1 = ax.get_legend_handles_labels()
    lines_2, labels_2 = ax2.get_legend_handles_labels()
    ax2.legend(lines_1 + lines_2, labels_1 + labels_2, loc="lower right")
    fig.tight_layout()

    plot_path = output_dir / "train_concept_coverage_rate_distribution.png"
    stats_path = output_dir / "train_concept_coverage_rate_summary.json"
    coverage_path = output_dir / "train_concept_coverage_rate.csv"

    fig.savefig(plot_path, dpi=200)
    coverage.to_csv(coverage_path, index=False)
    stats = {
        "total_concept_count": total_concept_count,
        "student_count": int(len(coverage)),
        "coverage_rate_summary": {
            "min": float(coverage["train_concept_coverage_rate"].min()),
            "p10": float(coverage["train_concept_coverage_rate"].quantile(0.10)),
            "p25": float(coverage["train_concept_coverage_rate"].quantile(0.25)),
            "p50": float(coverage["train_concept_coverage_rate"].quantile(0.50)),
            "p75": float(coverage["train_concept_coverage_rate"].quantile(0.75)),
            "p90": float(coverage["train_concept_coverage_rate"].quantile(0.90)),
            "max": float(coverage["train_concept_coverage_rate"].max()),
            "mean": float(coverage["train_concept_coverage_rate"].mean()),
        },
    }
    stats_path.write_text(json.dumps(stats, indent=2), encoding="utf-8")

    print(f"Saved plot to {plot_path}")
    print(f"Saved coverage table to {coverage_path}")
    print(f"Saved summary to {stats_path}")
    print(json.dumps(stats, indent=2))


if __name__ == "__main__":
    main()
