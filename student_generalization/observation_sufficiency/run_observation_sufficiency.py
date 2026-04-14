from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import pandas as pd
import torch

from neuralcd.data import build_dataloaders, infer_dataset_stats, parse_cpt_seq
from neuralcd.engine import binary_auc
from neuralcd.model import NeuralCD


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Run observation sufficiency sensitivity experiments for NeuralCD."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/assist-09/observation_sufficiency",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim-1", type=int, default=512)
    parser.add_argument("--hidden-dim-2", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--small-student-threshold", type=int, default=30)
    parser.add_argument("--small-interaction-threshold", type=int, default=500)
    return parser.parse_args()


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def build_student_stats(train_frame: pd.DataFrame, test_frame: pd.DataFrame) -> pd.DataFrame:
    train_frame = train_frame.copy()
    train_frame["cpt_list"] = train_frame["cpt_seq"].map(parse_cpt_seq)

    interaction_stats = (
        train_frame.groupby("stu_id")
        .agg(
            train_interaction_count=("stu_id", "size"),
            train_exercise_count=("exer_id", "nunique"),
        )
        .reset_index()
    )
    coverage_stats = (
        train_frame.groupby("stu_id")["cpt_list"]
        .apply(lambda rows: len(set(concept for seq in rows for concept in seq)))
        .reset_index(name="train_unique_concept_coverage")
    )
    test_stats = (
        test_frame.groupby("stu_id")
        .agg(test_interaction_count=("stu_id", "size"))
        .reset_index()
    )

    merged = interaction_stats.merge(coverage_stats, on="stu_id", how="inner").merge(
        test_stats, on="stu_id", how="left"
    )
    merged["test_interaction_count"] = merged["test_interaction_count"].fillna(0).astype(int)
    merged["in_test"] = merged["test_interaction_count"] > 0
    merged["depth_per_concept"] = (
        merged["train_interaction_count"] / merged["train_unique_concept_coverage"].clip(lower=1)
    )
    return merged


def load_model(
    data_dir: Path,
    checkpoint: Path,
    hidden_dim_1: int,
    hidden_dim_2: int,
    dropout: float,
    device: torch.device,
) -> tuple[NeuralCD, int]:
    stats = infer_dataset_stats(data_dir)
    model = NeuralCD(
        num_students=stats.num_students,
        num_exercises=stats.num_exercises,
        num_concepts=stats.num_concepts,
        hidden_dim_1=hidden_dim_1,
        hidden_dim_2=hidden_dim_2,
        dropout=dropout,
    ).to(device)
    model.load_state_dict(torch.load(checkpoint, map_location=device))
    return model, stats.num_concepts


def predict_test(
    data_dir: Path,
    model: NeuralCD,
    num_concepts: int,
    batch_size: int,
    device: torch.device,
) -> pd.DataFrame:
    test_frame = pd.read_csv(data_dir / "test.csv").copy()
    loaders = build_dataloaders(
        data_dir=data_dir,
        batch_size=batch_size,
        num_concepts=num_concepts,
        num_workers=0,
    )
    predictions: list[float] = []
    model.eval()
    with torch.no_grad():
        for batch in loaders["test"]:
            batch = {key: value.to(device) for key, value in batch.items()}
            scores = model(batch["stu_id"], batch["exer_id"], batch["q_mask"])
            predictions.extend(scores.detach().cpu().tolist())
    test_frame["pred"] = predictions
    return test_frame


def add_warning(
    student_count: int,
    interaction_count: int,
    small_student_threshold: int,
    small_interaction_threshold: int,
) -> str:
    warnings: list[str] = []
    if student_count < small_student_threshold:
        warnings.append("few_students")
    if interaction_count < small_interaction_threshold:
        warnings.append("few_test_interactions")
    return ",".join(warnings)


def compute_group_metrics(
    frame: pd.DataFrame,
    group_col: str,
    small_student_threshold: int,
    small_interaction_threshold: int,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for group, group_frame in frame.groupby(group_col, dropna=False, observed=False):
        labels = group_frame["label"].astype(float).to_numpy()
        scores = group_frame["pred"].astype(float).to_numpy()
        predictions = (scores >= 0.5).astype(float)
        student_count = int(group_frame["stu_id"].nunique())
        interaction_count = int(len(group_frame))
        rows.append(
            {
                "group": str(group),
                "student_count": student_count,
                "test_interaction_count": interaction_count,
                "avg_train_interaction_count": float(group_frame["train_interaction_count"].mean()),
                "avg_train_unique_concept_coverage": float(
                    group_frame["train_unique_concept_coverage"].mean()
                ),
                "avg_depth_per_concept": float(group_frame["depth_per_concept"].mean()),
                "auc": float(binary_auc(labels, scores)) if interaction_count else 0.5,
                "acc": float((predictions == labels).mean()) if interaction_count else 0.0,
                "warning": add_warning(
                    student_count=student_count,
                    interaction_count=interaction_count,
                    small_student_threshold=small_student_threshold,
                    small_interaction_threshold=small_interaction_threshold,
                ),
            }
        )
    return pd.DataFrame(rows)


def build_b1_groups(student_stats: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    test_students = student_stats[student_stats["in_test"]].copy()
    depth_threshold = float(test_students["train_interaction_count"].median())
    test_students["depth_group"] = np.where(
        test_students["train_interaction_count"] <= depth_threshold,
        "LowDepth",
        "HighDepth",
    )

    breadth_frames: list[pd.DataFrame] = []
    breadth_meta: dict[str, list[float]] = {}
    labels = ["LowBreadth", "MidBreadth", "HighBreadth"]
    for depth_group, depth_frame in test_students.groupby("depth_group", observed=False):
        depth_frame = depth_frame.copy()
        depth_frame["breadth_group"] = pd.qcut(
            depth_frame["train_unique_concept_coverage"],
            q=3,
            labels=labels,
            duplicates="drop",
        )
        breadth_frames.append(depth_frame)
        breadth_meta[depth_group] = [
            float(depth_frame["train_unique_concept_coverage"].quantile(q))
            for q in [1 / 3, 2 / 3]
        ]

    grouped = pd.concat(breadth_frames, ignore_index=True)
    grouped["b1_group"] = grouped["depth_group"] + "-" + grouped["breadth_group"].astype(str)
    summary = {
        "depth_threshold_median_train_interaction_count": depth_threshold,
        "breadth_quantiles_within_depth": breadth_meta,
    }
    return grouped, summary


def build_b2_groups(student_stats: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, object]]:
    test_students = student_stats[student_stats["in_test"]].copy()
    labels = ["LowDPC", "MidDPC", "HighDPC"]
    test_students["b2_group"] = pd.qcut(
        test_students["depth_per_concept"],
        q=3,
        labels=labels,
        duplicates="drop",
    )
    summary = {
        "depth_per_concept_quantiles": [
            float(test_students["depth_per_concept"].quantile(q)) for q in [1 / 3, 2 / 3]
        ]
    }
    return test_students, summary


def create_text_summary(
    b1_metrics: pd.DataFrame,
    b2_metrics: pd.DataFrame,
    b1_meta: dict[str, object],
    b2_meta: dict[str, object],
) -> dict[str, str]:
    low_depth_mean_auc = float(
        b1_metrics[b1_metrics["group"].str.startswith("LowDepth")]["auc"].mean()
    )
    high_depth_mean_auc = float(
        b1_metrics[b1_metrics["group"].str.startswith("HighDepth")]["auc"].mean()
    )
    low_depth_breadth = (
        b1_metrics[b1_metrics["group"].str.startswith("LowDepth")]
        .sort_values("avg_train_unique_concept_coverage")[["group", "auc"]]
        .to_dict(orient="records")
    )
    high_depth_breadth = (
        b1_metrics[b1_metrics["group"].str.startswith("HighDepth")]
        .sort_values("avg_train_unique_concept_coverage")[["group", "auc"]]
        .to_dict(orient="records")
    )
    b2_sorted = b2_metrics.sort_values("avg_depth_per_concept")[["group", "auc", "acc"]].to_dict(
        orient="records"
    )
    return {
        "depth_difference": (
            f"HighDepth 平均 AUC 为 {high_depth_mean_auc:.4f}，"
            f"LowDepth 平均 AUC 为 {low_depth_mean_auc:.4f}。"
        ),
        "low_depth_breadth_trend": f"LowDepth 层内 breadth 变化对应 AUC：{low_depth_breadth}",
        "high_depth_breadth_trend": f"HighDepth 层内 breadth 变化对应 AUC：{high_depth_breadth}",
        "dpc_trend": f"按 depth_per_concept 分组后的性能顺序：{b2_sorted}",
        "support_statement": (
            "若 LowDepth 组整体更差，且 breadth 增大后性能下降或不稳定，同时 HighDPC 组更优，"
            "则支持“训练交互不足或被分散到更多知识点上时，模型泛化能力减弱”的论点。"
        ),
        "b1_meta": json.dumps(b1_meta, ensure_ascii=False),
        "b2_meta": json.dumps(b2_meta, ensure_ascii=False),
    }


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    train_frame = pd.read_csv(data_dir / "train.csv")
    test_frame = pd.read_csv(data_dir / "test.csv")
    student_stats = build_student_stats(train_frame, test_frame)
    model, num_concepts = load_model(
        data_dir=data_dir,
        checkpoint=checkpoint,
        hidden_dim_1=args.hidden_dim_1,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
        device=device,
    )
    test_predictions = predict_test(
        data_dir=data_dir,
        model=model,
        num_concepts=num_concepts,
        batch_size=args.batch_size,
        device=device,
    )

    b1_students, b1_meta = build_b1_groups(student_stats)
    b1_eval_frame = test_predictions.merge(
        b1_students[
            [
                "stu_id",
                "train_interaction_count",
                "train_unique_concept_coverage",
                "depth_per_concept",
                "depth_group",
                "breadth_group",
                "b1_group",
            ]
        ],
        on="stu_id",
        how="left",
    )
    b1_metrics = compute_group_metrics(
        frame=b1_eval_frame,
        group_col="b1_group",
        small_student_threshold=args.small_student_threshold,
        small_interaction_threshold=args.small_interaction_threshold,
    ).sort_values("group").reset_index(drop=True)

    b2_students, b2_meta = build_b2_groups(student_stats)
    b2_eval_frame = test_predictions.merge(
        b2_students[
            [
                "stu_id",
                "train_interaction_count",
                "train_unique_concept_coverage",
                "depth_per_concept",
                "b2_group",
            ]
        ],
        on="stu_id",
        how="left",
    )
    b2_metrics = compute_group_metrics(
        frame=b2_eval_frame,
        group_col="b2_group",
        small_student_threshold=args.small_student_threshold,
        small_interaction_threshold=args.small_interaction_threshold,
    ).sort_values("group").reset_index(drop=True)

    b1_metrics_path = output_dir / "b1_group_metrics.csv"
    b2_metrics_path = output_dir / "b2_group_metrics.csv"
    b1_summary_path = output_dir / "b1_summary.json"
    b2_summary_path = output_dir / "b2_summary.json"

    b1_metrics.to_csv(b1_metrics_path, index=False)
    b2_metrics.to_csv(b2_metrics_path, index=False)

    common_summary = {
        "data_dir": str(data_dir),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "seed": args.seed,
        "deterministic_grouping": True,
        "small_student_threshold": args.small_student_threshold,
        "small_interaction_threshold": args.small_interaction_threshold,
    }
    text_summary = create_text_summary(b1_metrics, b2_metrics, b1_meta, b2_meta)

    b1_summary = {
        **common_summary,
        "experiment": "B1",
        **b1_meta,
        "result_summary": text_summary,
    }
    b2_summary = {
        **common_summary,
        "experiment": "B2",
        **b2_meta,
        "result_summary": text_summary,
    }

    b1_summary_path.write_text(json.dumps(b1_summary, indent=2, ensure_ascii=False), encoding="utf-8")
    b2_summary_path.write_text(json.dumps(b2_summary, indent=2, ensure_ascii=False), encoding="utf-8")

    print("B1 metrics:")
    print(b1_metrics.to_string(index=False))
    print("B2 metrics:")
    print(b2_metrics.to_string(index=False))
    print(f"Saved B1 metrics to {b1_metrics_path}")
    print(f"Saved B1 summary to {b1_summary_path}")
    print(f"Saved B2 metrics to {b2_metrics_path}")
    print(f"Saved B2 summary to {b2_summary_path}")


if __name__ == "__main__":
    main()
