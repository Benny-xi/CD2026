from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Analyze a student-level concept-heldout split in process_data-compatible format."
    )
    parser.add_argument(
        "--input-dir",
        type=str,
        default="data/assist-09/concept_heldout_process_data",
    )
    return parser.parse_args()


def split_count(frame: pd.DataFrame, split: str) -> int:
    return int((frame["assigned_split"] == split).sum())


def parse_partition_values(value: object) -> set[str]:
    if pd.isna(value):
        return set()
    text = str(value).strip()
    if not text:
        return set()
    return {item for item in text.split(",") if item}


def read_split_csv(input_dir: Path, primary_name: str, legacy_name: str) -> pd.DataFrame:
    primary_path = input_dir / primary_name
    if primary_path.exists():
        return pd.read_csv(primary_path)
    return pd.read_csv(input_dir / legacy_name)


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)

    student_partition = pd.read_csv(input_dir / "student_concept_partition.csv")
    assignment = pd.read_csv(input_dir / "interaction_assignment.csv")
    split_summary = json.loads((input_dir / "split_summary.json").read_text(encoding="utf-8"))

    train_df = read_split_csv(input_dir, "train.csv", "train_concept_heldout.csv")
    val_df = read_split_csv(input_dir, "valid.csv", "val_concept_heldout.csv")
    test_df = read_split_csv(input_dir, "test.csv", "test_concept_heldout.csv")

    validation_checks = {
        "train_val_disjoint": True,
        "train_test_disjoint": True,
        "val_test_disjoint": True,
    }
    for row in student_partition.itertuples(index=False):
        train_set = parse_partition_values(row.train_concepts)
        val_set = parse_partition_values(row.val_concepts)
        test_set = parse_partition_values(row.test_concepts)
        validation_checks["train_val_disjoint"] &= train_set.isdisjoint(val_set)
        validation_checks["train_test_disjoint"] &= train_set.isdisjoint(test_set)
        validation_checks["val_test_disjoint"] &= val_set.isdisjoint(test_set)

    test_assignment = assignment[assignment["assigned_split"] == "test"].copy()
    test_seen_counts = (
        test_assignment["seen_status"].value_counts().reindex(["SeenOnly", "PartiallyUnseen", "FullyUnseen"], fill_value=0)
    )

    heldout_analysis = {
        "total_students": int(student_partition["stu_id"].nunique()),
        "eligible_students": int(student_partition["eligible"].sum()),
        "filtered_students": int((~student_partition["eligible"]).sum()),
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "mixed_count": split_count(assignment, "mixed"),
        "mixed_ratio": float((assignment["assigned_split"] == "mixed").mean()),
        "train_student_count": int(train_df["stu_id"].nunique()),
        "val_student_count": int(val_df["stu_id"].nunique()) if len(val_df) else 0,
        "test_student_count": int(test_df["stu_id"].nunique()) if len(test_df) else 0,
        "avg_heldout_concepts_per_student": float(
            (student_partition["val_concept_count"] + student_partition["test_concept_count"]).mean()
        ),
        "test_seen_status_counts": {key: int(value) for key, value in test_seen_counts.to_dict().items()},
        "test_fully_unseen_ratio": float(test_seen_counts["FullyUnseen"] / max(len(test_assignment), 1)),
        "validation_checks": validation_checks,
        "protocol_note": "This protocol guarantees per-student concept-heldout, not global concept-disjoint.",
        "target_ratio_note": "Target concept ratio is approximately 7:1:2 on concept partitions, not exact interaction counts.",
        "split_summary_reference": split_summary,
    }

    heldout_analysis_path = input_dir / "heldout_analysis.json"
    heldout_analysis_path.write_text(
        json.dumps(heldout_analysis, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )

    print(json.dumps(heldout_analysis, indent=2, ensure_ascii=False))
    print(f"Saved heldout analysis to {heldout_analysis_path}")


if __name__ == "__main__":
    main()
