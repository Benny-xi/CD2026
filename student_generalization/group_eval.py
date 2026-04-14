from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd
import torch

from neuralcd.data import build_dataloaders, infer_dataset_stats, parse_cpt_seq
from neuralcd.engine import binary_auc
from neuralcd.model import NeuralCD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Evaluate NeuralCD by student groups defined from training concept coverage."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/assist-09/student_generalization",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim-1", type=int, default=512)
    parser.add_argument("--hidden-dim-2", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--num-groups", type=int, default=4)
    parser.add_argument(
        "--group-mode",
        type=str,
        default="quantile",
        choices=["quantile", "stratified"],
    )
    parser.add_argument(
        "--interaction-threshold",
        type=int,
        default=50,
        help="Threshold used in stratified mode to split low/high interaction students.",
    )
    parser.add_argument(
        "--coverage-bins",
        nargs="+",
        type=int,
        default=[0, 4, 8, 16, 999],
        help="Coverage bin edges used in stratified mode.",
    )
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_student_coverage(train_frame: pd.DataFrame) -> pd.DataFrame:
    train_frame = train_frame.copy()
    train_frame["cpt_list"] = train_frame["cpt_seq"].map(parse_cpt_seq)

    interaction_stats = (
        train_frame.groupby("stu_id")
        .agg(train_interaction_count=("stu_id", "size"))
        .reset_index()
    )
    coverage = (
        train_frame.groupby("stu_id")["cpt_list"]
        .apply(lambda rows: len(set(concept for seq in rows for concept in seq)))
        .reset_index(name="train_unique_concept_coverage")
    )
    return interaction_stats.merge(coverage, on="stu_id", how="inner")


def assign_groups(
    coverage_frame: pd.DataFrame,
    test_students: pd.Series,
    num_groups: int,
) -> pd.DataFrame:
    test_coverage = coverage_frame[coverage_frame["stu_id"].isin(test_students.unique())].copy()
    test_coverage["group"] = pd.qcut(
        test_coverage["train_unique_concept_coverage"],
        q=num_groups,
        labels=[f"Q{i}" for i in range(1, num_groups + 1)],
        duplicates="drop",
    )
    return test_coverage


def assign_stratified_groups(
    coverage_frame: pd.DataFrame,
    test_students: pd.Series,
    interaction_threshold: int,
    coverage_bins: list[int],
) -> pd.DataFrame:
    test_coverage = coverage_frame[coverage_frame["stu_id"].isin(test_students.unique())].copy()
    test_coverage["interaction_band"] = test_coverage["train_interaction_count"].map(
        lambda value: "LowInter" if value <= interaction_threshold else "HighInter"
    )

    coverage_labels = [f"Cov{i}" for i in range(1, len(coverage_bins))]
    test_coverage["coverage_band"] = pd.cut(
        test_coverage["train_unique_concept_coverage"],
        bins=coverage_bins,
        labels=coverage_labels,
        include_lowest=True,
    )
    test_coverage["group"] = test_coverage["interaction_band"] + "-" + test_coverage["coverage_band"].astype(str)
    return test_coverage


def predict_test(
    model: NeuralCD,
    data_dir: Path,
    batch_size: int,
    num_concepts: int,
    device: torch.device,
) -> pd.DataFrame:
    test_frame = pd.read_csv(data_dir / "test.csv").copy()
    loaders = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_concepts=num_concepts,
        num_workers=0,
    )
    test_loader = loaders["test"]

    predictions: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in test_loader:
            batch = {key: value.to(device) for key, value in batch.items()}
            scores = model(batch["stu_id"], batch["exer_id"], batch["q_mask"])
            predictions.extend(scores.detach().cpu().tolist())

    test_frame["pred"] = predictions
    return test_frame


def compute_group_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, float | int | str]] = []
    for group, group_frame in frame.groupby("group", dropna=False, observed=False):
        labels = group_frame["label"].astype(float).to_numpy()
        scores = group_frame["pred"].astype(float).to_numpy()
        predictions = (scores >= 0.5).astype(float)
        auc = binary_auc(labels, scores) if len(group_frame) else 0.5
        acc = float((predictions == labels).mean()) if len(group_frame) else 0.0
        rows.append(
            {
                "group": str(group),
                "student_count": int(group_frame["stu_id"].nunique()),
                "interaction_count": int(len(group_frame)),
                "avg_train_unique_concept_coverage": float(
                    group_frame["train_unique_concept_coverage"].mean()
                ),
                "auc": float(auc),
                "acc": float(acc),
            }
        )
    return pd.DataFrame(rows).sort_values("group").reset_index(drop=True)


def main() -> None:
    args = parse_args()
    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    stats = infer_dataset_stats(data_dir)
    model = NeuralCD(
        num_students=stats.num_students,
        num_exercises=stats.num_exercises,
        num_concepts=stats.num_concepts,
        hidden_dim_1=args.hidden_dim_1,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
    ).to(device)
    model.load_state_dict(torch.load(args.checkpoint, map_location=device))

    train_frame = pd.read_csv(data_dir / "train.csv")
    coverage_frame = build_student_coverage(train_frame)
    test_predictions = predict_test(
        model=model,
        data_dir=data_dir,
        batch_size=args.batch_size,
        num_concepts=stats.num_concepts,
        device=device,
    )
    if args.group_mode == "quantile":
        grouped_students = assign_groups(
            coverage_frame=coverage_frame,
            test_students=test_predictions["stu_id"],
            num_groups=args.num_groups,
        )
    else:
        grouped_students = assign_stratified_groups(
            coverage_frame=coverage_frame,
            test_students=test_predictions["stu_id"],
            interaction_threshold=args.interaction_threshold,
            coverage_bins=args.coverage_bins,
        )
    merged = test_predictions.merge(grouped_students, on="stu_id", how="left")
    result = compute_group_metrics(merged)

    result_path = output_dir / "group_metrics.csv"
    summary_path = output_dir / "summary.json"

    result.to_csv(result_path, index=False)
    summary_path.write_text(
        json.dumps(
            {
                "data_dir": str(data_dir),
                "checkpoint": str(args.checkpoint),
                "device": str(device),
                "num_groups": args.num_groups,
                "group_mode": args.group_mode,
                "interaction_threshold": args.interaction_threshold,
                "coverage_bins": args.coverage_bins,
            },
            indent=2,
        ),
        encoding="utf-8",
    )

    print(result.to_string(index=False))
    print(f"Saved grouped metrics to {result_path}")
    print(f"Saved summary to {summary_path}")


if __name__ == "__main__":
    main()
