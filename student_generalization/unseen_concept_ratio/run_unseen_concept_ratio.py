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
        description="Run the unseen concept ratio experiment for NeuralCD."
    )
    parser.add_argument("--data-dir", type=str, required=True)
    parser.add_argument("--checkpoint", type=str, required=True)
    parser.add_argument(
        "--output-dir",
        type=str,
        default="outputs/assist-09/unseen_concept_ratio",
    )
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim-1", type=int, default=512)
    parser.add_argument("--hidden-dim-2", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    parser.add_argument("--seed", type=int, default=2026)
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


def build_train_concept_map(train_frame: pd.DataFrame) -> dict[int, set[int]]:
    train_frame = train_frame.copy()
    train_frame["cpt_list"] = train_frame["cpt_seq"].map(parse_cpt_seq)
    concept_map: dict[int, set[int]] = {}
    for row in train_frame.itertuples(index=False):
        stu_id = int(row.stu_id)
        if stu_id not in concept_map:
            concept_map[stu_id] = set()
        concept_map[stu_id].update(row.cpt_list)
    return concept_map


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


def annotate_unseen_ratio(test_frame: pd.DataFrame, train_concepts: dict[int, set[int]]) -> pd.DataFrame:
    annotated = test_frame.copy()
    annotated["question_concepts"] = annotated["cpt_seq"].map(parse_cpt_seq)

    def compute_ratio(row: pd.Series) -> tuple[float, int, int]:
        question_concepts = set(row["question_concepts"])
        seen = train_concepts.get(int(row["stu_id"]), set())
        unseen = question_concepts - seen
        total = max(len(question_concepts), 1)
        return len(unseen) / total, len(question_concepts), len(unseen)

    stats = annotated.apply(compute_ratio, axis=1, result_type="expand")
    stats.columns = ["unseen_concept_ratio", "question_concept_count", "unseen_concept_count"]
    annotated = pd.concat([annotated, stats], axis=1)

    def assign_group(value: float) -> str:
        if value == 0:
            return "SeenOnly"
        if value == 1:
            return "FullyUnseen"
        return "PartiallyUnseen"

    annotated["group"] = annotated["unseen_concept_ratio"].map(assign_group)
    return annotated


def compute_group_metrics(frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_order = ["SeenOnly", "PartiallyUnseen", "FullyUnseen"]
    for group in group_order:
        group_frame = frame[frame["group"] == group].copy()
        labels = group_frame["label"].astype(float).to_numpy()
        scores = group_frame["pred"].astype(float).to_numpy()
        predictions = (scores >= 0.5).astype(float)
        sample_count = int(len(group_frame))
        student_count = int(group_frame["stu_id"].nunique())
        rows.append(
            {
                "group": group,
                "sample_count": sample_count,
                "student_count": student_count,
                "avg_question_concept_count": float(group_frame["question_concept_count"].mean()) if sample_count else 0.0,
                "avg_unseen_concept_ratio": float(group_frame["unseen_concept_ratio"].mean()) if sample_count else 0.0,
                "positive_label_ratio": float(group_frame["label"].mean()) if sample_count else 0.0,
                "auc": float(binary_auc(labels, scores)) if sample_count else 0.5,
                "acc": float((predictions == labels).mean()) if sample_count else 0.0,
            }
        )
    return pd.DataFrame(rows)


def write_summary(path: Path, payload: dict[str, object]) -> None:
    path.write_text(json.dumps(payload, indent=2, ensure_ascii=False), encoding="utf-8")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    checkpoint = Path(args.checkpoint)
    output_dir = Path(args.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    device = resolve_device(args.device)

    train_frame = pd.read_csv(data_dir / "train.csv")
    train_concepts = build_train_concept_map(train_frame)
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
    annotated = annotate_unseen_ratio(test_predictions, train_concepts)
    group_metrics = compute_group_metrics(annotated)

    annotated_path = output_dir / "test_samples_with_unseen_ratio.csv"
    metrics_path = output_dir / "c1_group_metrics.csv"
    summary_path = output_dir / "c1_summary.json"

    annotated.drop(columns=["question_concepts"]).to_csv(annotated_path, index=False)
    group_metrics.to_csv(metrics_path, index=False)

    main_summary = {
        "data_dir": str(data_dir),
        "checkpoint": str(checkpoint),
        "device": str(device),
        "seed": args.seed,
        "deterministic_grouping": True,
        "support_statement": (
            "若 SeenOnly > PartiallyUnseen > FullyUnseen，则支持“当测试样本涉及更多未观测知识点时，"
            "NeuralCD 的性能下降”的论点。"
        ),
    }
    write_summary(summary_path, main_summary)

    single_concept = annotated[annotated["question_concept_count"] == 1].copy()
    single_metrics = compute_group_metrics(single_concept)
    single_annotated_path = output_dir / "single_concept_test_samples_with_unseen_ratio.csv"
    single_metrics_path = output_dir / "c1_single_concept_group_metrics.csv"
    single_summary_path = output_dir / "c1_single_concept_summary.json"
    single_concept.drop(columns=["question_concepts"]).to_csv(single_annotated_path, index=False)
    single_metrics.to_csv(single_metrics_path, index=False)
    write_summary(
        single_summary_path,
        {
            **main_summary,
            "subset": "single_concept_questions_only",
            "support_statement": (
                "若单知识点题子集上仍然出现 SeenOnly > PartiallyUnseen > FullyUnseen，"
                "则说明性能下降并不只是多知识点题复杂度造成的。"
            ),
        },
    )

    print("Main experiment:")
    print(group_metrics.to_string(index=False))
    print("Single-concept subset:")
    print(single_metrics.to_string(index=False))
    print(f"Saved main metrics to {metrics_path}")
    print(f"Saved main summary to {summary_path}")
    print(f"Saved single-concept metrics to {single_metrics_path}")
    print(f"Saved single-concept summary to {single_summary_path}")


if __name__ == "__main__":
    main()
