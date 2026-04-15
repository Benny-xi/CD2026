from __future__ import annotations

import argparse
import json
import math
import random
from pathlib import Path

import pandas as pd

from neuralcd.data import parse_cpt_seq


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a student-level concept-heldout split and save process_data-compatible train/valid/test CSV files."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="data/assist-09/concept_heldout_process_data",
        help="Output directory. By default this writes process_data-compatible files under data/assist-09/concept_heldout_process_data.",
    )
    parser.add_argument("--mode", type=str, default="strict", choices=["strict", "analysis"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--min-interactions-per-student", type=int, default=15)
    parser.add_argument("--min-unique-concepts-per-student", type=int, default=5)
    return parser.parse_args()


def load_all_interactions(data_dir: Path) -> pd.DataFrame:
    split_paths = [data_dir / split for split in ("train.csv", "valid.csv", "test.csv")]
    if all(path.exists() for path in split_paths):
        frames = [pd.read_csv(path) for path in split_paths]
        frame = pd.concat(frames, ignore_index=True)
    else:
        data_path = data_dir / "data.csv"
        frame = pd.read_csv(data_path)
    frame = frame.copy()
    frame["cpt_list"] = frame["cpt_seq"].map(parse_cpt_seq)
    frame["cpt_seq"] = frame["cpt_list"].map(to_str)
    return frame


def compute_student_summary(frame: pd.DataFrame) -> pd.DataFrame:
    summary = (
        frame.groupby("stu_id")
        .agg(
            interaction_count=("stu_id", "size"),
            exercise_count=("exer_id", "nunique"),
        )
        .reset_index()
    )
    concept_summary = (
        frame.groupby("stu_id")["cpt_list"]
        .apply(lambda rows: sorted(set(concept for seq in rows for concept in seq)))
        .reset_index(name="all_concepts")
    )
    summary = summary.merge(concept_summary, on="stu_id", how="inner")
    summary["unique_concept_count"] = summary["all_concepts"].map(len)
    return summary


def partition_student_concepts(concepts: list[int], rng: random.Random) -> tuple[list[int], list[int], list[int]]:
    shuffled = list(concepts)
    rng.shuffle(shuffled)
    n = len(shuffled)

    train_n = int(round(n * 0.7))
    val_n = int(round(n * 0.1))
    train_n = max(train_n, 1)
    val_n = max(val_n, 1)
    if train_n + val_n >= n:
        train_n = max(1, n - 2)
        val_n = 1
    test_n = n - train_n - val_n
    if test_n <= 0:
        test_n = 1
        if train_n > val_n:
            train_n -= 1
        else:
            val_n -= 1

    c_train = sorted(shuffled[:train_n])
    c_val = sorted(shuffled[train_n : train_n + val_n])
    c_test = sorted(shuffled[train_n + val_n :])
    return c_train, c_val, c_test


def to_str(values: list[int]) -> str:
    return ",".join(str(value) for value in values)


def assign_sample(
    question_concepts: set[int],
    c_train: set[int],
    c_val: set[int],
    c_test: set[int],
) -> tuple[str, str]:
    if question_concepts.issubset(c_train):
        return "train", "subset_train"
    if question_concepts.issubset(c_val):
        return "val", "subset_val"
    if question_concepts.issubset(c_test):
        return "test", "subset_test"
    return "mixed", "cross_partition"


def seen_status(question_concepts: set[int], c_train: set[int]) -> str:
    unseen = question_concepts - c_train
    if len(unseen) == 0:
        return "SeenOnly"
    if len(unseen) == len(question_concepts):
        return "FullyUnseen"
    return "PartiallyUnseen"


def main() -> None:
    args = parse_args()
    rng = random.Random(args.seed)
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    frame = load_all_interactions(data_dir)
    student_summary = compute_student_summary(frame)
    student_summary["eligible"] = (
        (student_summary["interaction_count"] >= args.min_interactions_per_student)
        & (student_summary["unique_concept_count"] >= args.min_unique_concepts_per_student)
    )

    partition_rows: list[dict[str, object]] = []
    partition_map: dict[int, dict[str, set[int]]] = {}

    for row in student_summary.itertuples(index=False):
        stu_id = int(row.stu_id)
        concepts = list(row.all_concepts)
        if bool(row.eligible):
            local_rng = random.Random(args.seed + stu_id)
            c_train, c_val, c_test = partition_student_concepts(concepts, local_rng)
        else:
            c_train, c_val, c_test = sorted(concepts), [], []
        partition_map[stu_id] = {
            "train": set(c_train),
            "val": set(c_val),
            "test": set(c_test),
        }
        partition_rows.append(
            {
                "stu_id": stu_id,
                "eligible": bool(row.eligible),
                "interaction_count": int(row.interaction_count),
                "unique_concept_count": int(row.unique_concept_count),
                "train_concepts": to_str(c_train),
                "val_concepts": to_str(c_val),
                "test_concepts": to_str(c_test),
                "train_concept_count": len(c_train),
                "val_concept_count": len(c_val),
                "test_concept_count": len(c_test),
            }
        )

    assignment_rows: list[dict[str, object]] = []
    split_frames = {"train": [], "val": [], "test": []}

    for idx, row in frame.iterrows():
        stu_id = int(row["stu_id"])
        question_concepts = set(row["cpt_list"])
        partitions = partition_map[stu_id]

        if not student_summary.loc[student_summary["stu_id"] == stu_id, "eligible"].iloc[0]:
            split, reason = "train", "ineligible_student"
        else:
            split, reason = assign_sample(
                question_concepts=question_concepts,
                c_train=partitions["train"],
                c_val=partitions["val"],
                c_test=partitions["test"],
            )

        sample_seen_status = seen_status(question_concepts, partitions["train"])
        assignment_rows.append(
            {
                "row_id": int(idx),
                "stu_id": stu_id,
                "exer_id": int(row["exer_id"]),
                "cpt_seq": row["cpt_seq"],
                "label": row["label"],
                "assigned_split": split,
                "assignment_reason": reason,
                "seen_status": sample_seen_status,
                "question_concept_count": len(question_concepts),
            }
        )

        if split in split_frames:
            split_frames[split].append(row.drop(labels=["cpt_list"]).to_dict())

    student_partition = pd.DataFrame(partition_rows)
    interaction_assignment = pd.DataFrame(assignment_rows)
    student_summary_out = student_summary.copy()
    student_summary_out["all_concepts"] = student_summary_out["all_concepts"].map(to_str)

    train_df = pd.DataFrame(split_frames["train"])
    val_df = pd.DataFrame(split_frames["val"])
    test_df = pd.DataFrame(split_frames["test"])

    if args.mode == "strict":
        pass

    train_path = output_dir / "train.csv"
    val_path = output_dir / "valid.csv"
    test_path = output_dir / "test.csv"
    legacy_train_path = output_dir / "train_concept_heldout.csv"
    legacy_val_path = output_dir / "val_concept_heldout.csv"
    legacy_test_path = output_dir / "test_concept_heldout.csv"
    partition_path = output_dir / "student_concept_partition.csv"
    assignment_path = output_dir / "interaction_assignment.csv"
    student_summary_path = output_dir / "student_summary.csv"
    split_summary_path = output_dir / "split_summary.json"

    train_df.to_csv(train_path, index=False)
    val_df.to_csv(val_path, index=False)
    test_df.to_csv(test_path, index=False)
    train_df.to_csv(legacy_train_path, index=False)
    val_df.to_csv(legacy_val_path, index=False)
    test_df.to_csv(legacy_test_path, index=False)
    student_partition.to_csv(partition_path, index=False)
    interaction_assignment.to_csv(assignment_path, index=False)
    student_summary_out.to_csv(student_summary_path, index=False)

    total_rows = len(frame)
    split_summary = {
        "mode": args.mode,
        "seed": args.seed,
        "min_interactions_per_student": args.min_interactions_per_student,
        "min_unique_concepts_per_student": args.min_unique_concepts_per_student,
        "total_interactions": int(total_rows),
        "train_count": int(len(train_df)),
        "val_count": int(len(val_df)),
        "test_count": int(len(test_df)),
        "mixed_count": int((interaction_assignment["assigned_split"] == "mixed").sum()),
        "train_ratio": float(len(train_df) / total_rows),
        "val_ratio": float(len(val_df) / total_rows),
        "test_ratio": float(len(test_df) / total_rows),
        "mixed_ratio": float((interaction_assignment["assigned_split"] == "mixed").mean()),
        "total_students": int(student_summary_out["stu_id"].nunique()),
        "eligible_students": int(student_summary_out["eligible"].sum()),
        "filtered_students": int((~student_summary_out["eligible"]).sum()),
        "protocol_note": "This protocol guarantees per-student concept-heldout, not global concept-disjoint.",
    }
    split_summary_path.write_text(json.dumps(split_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print(json.dumps(split_summary, indent=2, ensure_ascii=False))
    print(f"Saved outputs to {output_dir}")


if __name__ == "__main__":
    main()
