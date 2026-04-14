from __future__ import annotations

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Plot stratified student generalization metrics."
    )
    parser.add_argument(
        "--metrics-csv",
        type=str,
        default="outputs/assist-09/student_generalization_stratified/group_metrics.csv",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/assist-09/student_generalization_stratified/group_metrics_bar.png",
    )
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    metrics_path = Path(args.metrics_csv)
    output_path = Path(args.output)
    output_path.parent.mkdir(parents=True, exist_ok=True)

    frame = pd.read_csv(metrics_path)
    frame[["interaction_band", "coverage_band"]] = frame["group"].str.split("-", expand=True)
    coverage_order = ["Cov1", "Cov2", "Cov3", "Cov4"]
    frame["coverage_band"] = pd.Categorical(frame["coverage_band"], categories=coverage_order, ordered=True)
    frame = frame.sort_values(["interaction_band", "coverage_band"])

    low = frame[frame["interaction_band"] == "LowInter"]
    high = frame[frame["interaction_band"] == "HighInter"]

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharey=False)
    x_low = range(len(low))
    x_high = range(len(high))

    width = 0.36

    axes[0].bar([x - width / 2 for x in x_low], low["auc"], width=width, label="AUC")
    axes[0].bar([x + width / 2 for x in x_low], low["acc"], width=width, label="ACC")
    axes[0].set_title("LowInter")
    axes[0].set_xlabel("Coverage Group")
    axes[0].set_ylabel("Metric Value")
    axes[0].set_xticks(list(x_low), low["coverage_band"].astype(str).tolist())
    axes[0].set_ylim(0.0, 1.0)
    axes[0].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].bar([x - width / 2 for x in x_high], high["auc"], width=width, label="AUC")
    axes[1].bar([x + width / 2 for x in x_high], high["acc"], width=width, label="ACC")
    axes[1].set_title("HighInter")
    axes[1].set_xlabel("Coverage Group")
    axes[1].set_ylabel("Metric Value")
    axes[1].set_xticks(list(x_high), high["coverage_band"].astype(str).tolist())
    axes[1].set_ylim(0.0, 1.0)
    axes[1].grid(True, axis="y", linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.suptitle("NeuralCD Student Generalization By Interaction Layer", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_path, dpi=200)
    print(f"Saved plot to {output_path}")


if __name__ == "__main__":
    main()
