from __future__ import annotations

import argparse
import json
from pathlib import Path

import matplotlib.pyplot as plt


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Plot AUC vs noise ratio for robustness experiments.")
    parser.add_argument(
        "--base-metrics",
        type=str,
        default="outputs/assist-09/neuralcd_paper/metrics.json",
    )
    parser.add_argument(
        "--robustness-root",
        type=str,
        default="outputs/assist-09/robustness_train_only_paper",
    )
    parser.add_argument(
        "--zero-drop-root",
        type=str,
        default="outputs/assist-09/robustness_train_only_zero_drop_paper",
    )
    parser.add_argument(
        "--output",
        type=str,
        default="outputs/assist-09/robustness_train_only_paper/auc_vs_noise_ratio.png",
    )
    parser.add_argument(
        "--output-dual",
        type=str,
        default="outputs/assist-09/robustness_train_only_paper/auc_acc_vs_noise_ratio.png",
    )
    parser.add_argument(
        "--output-compare",
        type=str,
        default="outputs/assist-09/robustness_train_only_paper/drop_compare_vs_replace.png",
    )
    parser.add_argument(
        "--output-drop-replace",
        type=str,
        default="outputs/assist-09/robustness_train_only_paper/drop_vs_replace.png",
    )
    parser.add_argument(
        "--ratios",
        nargs="+",
        type=int,
        default=[10, 20, 30, 40, 50, 60],
    )
    return parser.parse_args()


def load_metrics(metrics_path: Path) -> dict[str, float]:
    data = json.loads(metrics_path.read_text(encoding="utf-8"))
    return {
        "auc": float(data["test_auc"]),
        "acc": float(data["test_acc"]),
    }


def main() -> None:
    args = parse_args()
    base_metrics = Path(args.base_metrics)
    robustness_root = Path(args.robustness_root)
    zero_drop_root = Path(args.zero_drop_root)
    output_path = Path(args.output)
    output_dual_path = Path(args.output_dual)
    output_compare_path = Path(args.output_compare)
    output_drop_replace_path = Path(args.output_drop_replace)
    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_dual_path.parent.mkdir(parents=True, exist_ok=True)
    output_compare_path.parent.mkdir(parents=True, exist_ok=True)
    output_drop_replace_path.parent.mkdir(parents=True, exist_ok=True)

    clean_metrics = load_metrics(base_metrics)
    noise_ratios = [0, *args.ratios]
    auc_series = {
        "Drop Links": [clean_metrics["auc"]],
        "Replace Links": [clean_metrics["auc"]],
    }
    acc_series = {
        "Drop Links": [clean_metrics["acc"]],
        "Replace Links": [clean_metrics["acc"]],
    }

    for ratio in args.ratios:
        drop_metrics = load_metrics(robustness_root / f"drop_{ratio}" / "metrics.json")
        replace_metrics = load_metrics(robustness_root / f"replace_{ratio}" / "metrics.json")
        auc_series["Drop Links"].append(drop_metrics["auc"])
        auc_series["Replace Links"].append(replace_metrics["auc"])
        acc_series["Drop Links"].append(drop_metrics["acc"])
        acc_series["Replace Links"].append(replace_metrics["acc"])

    plt.figure(figsize=(8, 5))
    plt.plot(noise_ratios, auc_series["Drop Links"], marker="o", linewidth=2.2, label="Drop links")
    plt.plot(noise_ratios, auc_series["Replace Links"], marker="s", linewidth=2.2, label="Replace links")
    plt.axhline(clean_metrics["auc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    plt.xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    plt.xlabel("Noise Ratio")
    plt.ylabel("Test AUC")
    plt.title("NeuralCD Robustness on ASSIST-09")
    plt.grid(True, linestyle="--", alpha=0.35)
    plt.legend()
    plt.tight_layout()
    plt.savefig(output_path, dpi=200)
    print(f"Saved plot to {output_path}")

    fig, axes = plt.subplots(1, 2, figsize=(12, 5), sharex=True)

    axes[0].plot(noise_ratios, auc_series["Drop Links"], marker="o", linewidth=2.2, label="Drop links")
    axes[0].plot(noise_ratios, auc_series["Replace Links"], marker="s", linewidth=2.2, label="Replace links")
    axes[0].axhline(clean_metrics["auc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    axes[0].set_title("AUC")
    axes[0].set_xlabel("Noise Ratio")
    axes[0].set_ylabel("Test AUC")
    axes[0].set_xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    axes[0].grid(True, linestyle="--", alpha=0.35)
    axes[0].legend()

    axes[1].plot(noise_ratios, acc_series["Drop Links"], marker="o", linewidth=2.2, label="Drop links")
    axes[1].plot(noise_ratios, acc_series["Replace Links"], marker="s", linewidth=2.2, label="Replace links")
    axes[1].axhline(clean_metrics["acc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    axes[1].set_title("ACC")
    axes[1].set_xlabel("Noise Ratio")
    axes[1].set_ylabel("Test ACC")
    axes[1].set_xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    axes[1].grid(True, linestyle="--", alpha=0.35)
    axes[1].legend()

    fig.suptitle("NeuralCD Robustness on ASSIST-09", fontsize=13)
    fig.tight_layout()
    fig.savefig(output_dual_path, dpi=200)
    print(f"Saved dual plot to {output_dual_path}")

    compare_auc_series = {
        "Old Drop": [clean_metrics["auc"]],
        "Zero-Drop": [clean_metrics["auc"]],
        "Replace": [clean_metrics["auc"]],
    }
    compare_acc_series = {
        "Old Drop": [clean_metrics["acc"]],
        "Zero-Drop": [clean_metrics["acc"]],
        "Replace": [clean_metrics["acc"]],
    }

    for ratio in args.ratios:
        old_drop = load_metrics(robustness_root / f"drop_{ratio}" / "metrics.json")
        zero_drop = load_metrics(zero_drop_root / f"drop_{ratio}" / "metrics.json")
        replace = load_metrics(robustness_root / f"replace_{ratio}" / "metrics.json")
        compare_auc_series["Old Drop"].append(old_drop["auc"])
        compare_auc_series["Zero-Drop"].append(zero_drop["auc"])
        compare_auc_series["Replace"].append(replace["auc"])
        compare_acc_series["Old Drop"].append(old_drop["acc"])
        compare_acc_series["Zero-Drop"].append(zero_drop["acc"])
        compare_acc_series["Replace"].append(replace["acc"])

    fig2, axes2 = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    styles = {
        "Old Drop": {"marker": "o", "linewidth": 2.2},
        "Zero-Drop": {"marker": "^", "linewidth": 2.2},
        "Replace": {"marker": "s", "linewidth": 2.2},
    }

    for name in ["Old Drop", "Zero-Drop", "Replace"]:
        axes2[0].plot(noise_ratios, compare_auc_series[name], label=name, **styles[name])
    axes2[0].axhline(clean_metrics["auc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    axes2[0].set_title("AUC")
    axes2[0].set_xlabel("Noise Ratio")
    axes2[0].set_ylabel("Test AUC")
    axes2[0].set_xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    axes2[0].grid(True, linestyle="--", alpha=0.35)
    axes2[0].legend()

    for name in ["Old Drop", "Zero-Drop", "Replace"]:
        axes2[1].plot(noise_ratios, compare_acc_series[name], label=name, **styles[name])
    axes2[1].axhline(clean_metrics["acc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    axes2[1].set_title("ACC")
    axes2[1].set_xlabel("Noise Ratio")
    axes2[1].set_ylabel("Test ACC")
    axes2[1].set_xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    axes2[1].grid(True, linestyle="--", alpha=0.35)
    axes2[1].legend()

    fig2.suptitle("Old Drop vs Zero-Drop vs Replace on ASSIST-09", fontsize=13)
    fig2.tight_layout()
    fig2.savefig(output_compare_path, dpi=200)
    print(f"Saved comparison plot to {output_compare_path}")

    simple_auc_series = {
        "Drop": [clean_metrics["auc"]],
        "Replace": [clean_metrics["auc"]],
    }
    simple_acc_series = {
        "Drop": [clean_metrics["acc"]],
        "Replace": [clean_metrics["acc"]],
    }

    for ratio in args.ratios:
        drop_metrics = load_metrics(zero_drop_root / f"drop_{ratio}" / "metrics.json")
        replace_metrics = load_metrics(robustness_root / f"replace_{ratio}" / "metrics.json")
        simple_auc_series["Drop"].append(drop_metrics["auc"])
        simple_auc_series["Replace"].append(replace_metrics["auc"])
        simple_acc_series["Drop"].append(drop_metrics["acc"])
        simple_acc_series["Replace"].append(replace_metrics["acc"])

    fig3, axes3 = plt.subplots(1, 2, figsize=(12, 5), sharex=True)
    simple_styles = {
        "Drop": {"marker": "o", "linewidth": 2.2},
        "Replace": {"marker": "s", "linewidth": 2.2},
    }

    for name in ["Drop", "Replace"]:
        axes3[0].plot(noise_ratios, simple_auc_series[name], label=name, **simple_styles[name])
    axes3[0].axhline(clean_metrics["auc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    axes3[0].set_title("AUC")
    axes3[0].set_xlabel("Noise Ratio")
    axes3[0].set_ylabel("Test AUC")
    axes3[0].set_xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    axes3[0].grid(True, linestyle="--", alpha=0.35)
    axes3[0].legend()

    for name in ["Drop", "Replace"]:
        axes3[1].plot(noise_ratios, simple_acc_series[name], label=name, **simple_styles[name])
    axes3[1].axhline(clean_metrics["acc"], color="#888888", linestyle="--", linewidth=1.4, label="Clean baseline")
    axes3[1].set_title("ACC")
    axes3[1].set_xlabel("Noise Ratio")
    axes3[1].set_ylabel("Test ACC")
    axes3[1].set_xticks(noise_ratios, [f"{ratio}%" for ratio in noise_ratios])
    axes3[1].grid(True, linestyle="--", alpha=0.35)
    axes3[1].legend()

    fig3.suptitle("Drop vs Replace on ASSIST-09", fontsize=13)
    fig3.tight_layout()
    fig3.savefig(output_drop_replace_path, dpi=200)
    print(f"Saved drop-vs-replace plot to {output_drop_replace_path}")


if __name__ == "__main__":
    main()
