from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from neuralcd.data import parse_cpt_seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze student interaction and concept coverage distributions."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/assist-09/student_generalization",
    )
    return parser.parse_args()


def build_student_stats(train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> pd.DataFrame:
    train_frame = train_frame.copy()
    train_frame["cpt_list"] = train_frame["cpt_seq"].map(parse_cpt_seq)

    stats = (
        train_frame.groupby("stu_id")
        .agg(
            train_interaction_count=("stu_id", "size"),
            train_exercise_count=("exer_id", "nunique"),
        )
        .reset_index()
    )

    coverage = (
        train_frame.groupby("stu_id")["cpt_list"]
        .apply(lambda rows: len(set(concept for seq in rows for concept in seq)))
        .reset_index(name="train_unique_concept_coverage")
    )

    test_stats = (
        test_frame.groupby("stu_id")
        .agg(test_interaction_count=("stu_id", "size"))
        .reset_index()
    )

    merged = stats.merge(coverage, on="stu_id", how="inner").merge(test_stats, on="stu_id", how="left")
    merged["test_interaction_count"] = merged["test_interaction_count"].fillna(0).astype(int)
    merged["in_test"] = merged["test_interaction_count"] > 0
    return merged


def quantile_summary(series: pd.Series) -> dict[str, float]:
    return {
        "min": float(series.min()),
        "p10": float(series.quantile(0.10)),
        "p25": float(series.quantile(0.25)),
        "p50": float(series.quantile(0.50)),
        "p75": float(series.quantile(0.75)),
        "p90": float(series.quantile(0.90)),
        "p95": float(series.quantile(0.95)),
        "p99": float(series.quantile(0.99)),
        "max": float(series.max()),
        "mean": float(series.mean()),
    }


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_frame = pd.read_csv(data_dir / "train.csv")
    test_frame = pd.read_csv(data_dir / "test.csv")
    student_stats = build_student_stats(train_frame, test_frame)
    test_students = student_stats[student_stats["in_test"]].copy()

    corr = test_students[
        ["train_interaction_count", "train_unique_concept_coverage", "test_interaction_count"]
    ].corr(method="spearman")

    summary = {
        "all_students": int(len(student_stats)),
        "test_students": int(len(test_students)),
        "train_interaction_count": quantile_summary(test_students["train_interaction_count"]),
        "train_unique_concept_coverage": quantile_summary(test_students["train_unique_concept_coverage"]),
        "test_interaction_count": quantile_summary(test_students["test_interaction_count"]),
        "spearman_correlation": {
            "interaction_vs_coverage": float(corr.loc["train_interaction_count", "train_unique_concept_coverage"]),
            "interaction_vs_test": float(corr.loc["train_interaction_count", "test_interaction_count"]),
            "coverage_vs_test": float(corr.loc["train_unique_concept_coverage", "test_interaction_count"]),
        },
    }

    student_stats_path = output_dir / "student_stats.csv"
    summary_path = output_dir / "distribution_summary.json"

    student_stats.to_csv(student_stats_path, index=False)
    summary_path.write_text(json.dumps(summary, indent=2), encoding="utf-8")

    print("Train interaction count summary:")
    print(json.dumps(summary["train_interaction_count"], indent=2))
    print("Train unique concept coverage summary:")
    print(json.dumps(summary["train_unique_concept_coverage"], indent=2))
    print("Test interaction count summary:")
    print(json.dumps(summary["test_interaction_count"], indent=2))
    print("Spearman correlation:")
    print(json.dumps(summary["spearman_correlation"], indent=2))
    print(f"Saved student stats to {student_stats_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
