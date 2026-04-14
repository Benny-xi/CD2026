from __future__ import annotations

import argparse
import json
import random
from pathlib import Path

import numpy as np
import torch

from neuralcd.data import build_dataloaders, infer_dataset_stats
from neuralcd.engine import evaluate, fit
from neuralcd.model import NeuralCD


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train a modular NeuralCD model.")
    parser.add_argument("--data-dir", type=str, required=True, help="Directory with train/valid/test CSV files.")
    parser.add_argument("--output-dir", type=str, default="outputs/assist-09/neuralcd", help="Where to save logs and checkpoints.")
    parser.add_argument("--epochs", type=int, default=10)
    parser.add_argument("--batch-size", type=int, default=32)
    parser.add_argument("--hidden-dim-1", type=int, default=512)
    parser.add_argument("--hidden-dim-2", type=int, default=256)
    parser.add_argument("--dropout", type=float, default=0.5)
    parser.add_argument("--lr", type=float, default=0.002)
    parser.add_argument("--weight-decay", type=float, default=0.0)
    parser.add_argument("--scheduler-patience", type=int, default=0)
    parser.add_argument("--scheduler-factor", type=float, default=0.5)
    parser.add_argument("--min-lr", type=float, default=1e-5)
    parser.add_argument("--early-stop-patience", type=int, default=0)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--device", type=str, default="auto", choices=["auto", "cpu", "cuda"])
    return parser.parse_args()


def resolve_device(device_arg: str) -> torch.device:
    if device_arg == "cpu":
        return torch.device("cpu")
    if device_arg == "cuda":
        return torch.device("cuda")
    return torch.device("cuda" if torch.cuda.is_available() else "cpu")


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    data_dir = Path(args.data_dir)
    output_dir = Path(args.output_dir)
    device = resolve_device(args.device)

    stats = infer_dataset_stats(data_dir)
    print(
        "Dataset stats:",
        {
            "students": stats.num_students,
            "exercises": stats.num_exercises,
            "concepts": stats.num_concepts,
        },
    )
    print(f"Using device: {device}")

    loaders = build_dataloaders(
        data_dir=data_dir,
        batch_size=args.batch_size,
        num_concepts=stats.num_concepts,
        num_workers=args.num_workers,
    )

    model = NeuralCD(
        num_students=stats.num_students,
        num_exercises=stats.num_exercises,
        num_concepts=stats.num_concepts,
        hidden_dim_1=args.hidden_dim_1,
        hidden_dim_2=args.hidden_dim_2,
        dropout=args.dropout,
    ).to(device)

    history, best_model_path = fit(
        model=model,
        loaders=loaders,
        device=device,
        epochs=args.epochs,
        lr=args.lr,
        weight_decay=args.weight_decay,
        output_dir=output_dir,
        scheduler_patience=(args.scheduler_patience if args.scheduler_patience > 0 else None),
        scheduler_factor=args.scheduler_factor,
        min_lr=args.min_lr,
        early_stop_patience=(args.early_stop_patience if args.early_stop_patience > 0 else None),
    )

    model.load_state_dict(torch.load(best_model_path, map_location=device))
    criterion = torch.nn.BCELoss()
    test_metrics = evaluate(model, loaders["test"], device, criterion)
    print(
        f"Test  | loss={test_metrics.loss:.4f} auc={test_metrics.auc:.4f} acc={test_metrics.accuracy:.4f}"
    )

    output_dir.mkdir(parents=True, exist_ok=True)
    history_path = output_dir / "history.json"
    metrics_path = output_dir / "metrics.json"

    history_path.write_text(json.dumps(history, indent=2), encoding="utf-8")
    metrics_path.write_text(
        json.dumps(
            {
                "dataset": str(data_dir),
                "device": str(device),
                "best_model_path": str(best_model_path),
                "test_loss": test_metrics.loss,
                "test_auc": test_metrics.auc,
                "test_acc": test_metrics.accuracy,
            },
            indent=2,
        ),
        encoding="utf-8",
    )
    print(f"Saved history to {history_path}")
    print(f"Saved metrics to {metrics_path}")


if __name__ == "__main__":
    main()
