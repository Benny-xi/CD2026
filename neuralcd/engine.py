from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Iterable

import numpy as np
import torch
from torch import nn


@dataclass
class Metrics:
    loss: float
    auc: float
    accuracy: float


def binary_auc(y_true: np.ndarray, y_score: np.ndarray) -> float:
    y_true = y_true.astype(np.int64)
    pos_count = int(y_true.sum())
    neg_count = len(y_true) - pos_count
    if pos_count == 0 or neg_count == 0:
        return 0.5

    order = np.argsort(y_score, kind="mergesort")
    sorted_scores = y_score[order]
    sorted_true = y_true[order]

    ranks = np.empty(len(y_score), dtype=np.float64)
    start = 0
    while start < len(sorted_scores):
        end = start + 1
        while end < len(sorted_scores) and sorted_scores[end] == sorted_scores[start]:
            end += 1
        avg_rank = (start + end - 1) / 2.0 + 1.0
        ranks[start:end] = avg_rank
        start = end

    original_ranks = np.empty_like(ranks)
    original_ranks[order] = ranks
    pos_rank_sum = original_ranks[y_true == 1].sum()
    return float((pos_rank_sum - pos_count * (pos_count + 1) / 2.0) / (pos_count * neg_count))


def compute_metrics(y_true: list[float], y_score: list[float], loss: float) -> Metrics:
    labels = np.asarray(y_true, dtype=np.float32)
    scores = np.asarray(y_score, dtype=np.float32)
    predictions = (scores >= 0.5).astype(np.float32)
    accuracy = float((predictions == labels).mean()) if len(labels) else 0.0
    auc = binary_auc(labels, scores) if len(labels) else 0.5
    return Metrics(loss=loss, auc=auc, accuracy=accuracy)


def move_batch_to_device(batch: dict[str, torch.Tensor], device: torch.device) -> dict[str, torch.Tensor]:
    return {key: value.to(device) for key, value in batch.items()}


def run_epoch(
    model: nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    criterion: nn.Module,
    optimizer: torch.optim.Optimizer | None = None,
) -> Metrics:
    train_mode = optimizer is not None
    model.train(mode=train_mode)

    all_labels: list[float] = []
    all_scores: list[float] = []
    loss_sum = 0.0
    sample_count = 0

    for batch in dataloader:
        batch = move_batch_to_device(batch, device)
        predictions = model(batch["stu_id"], batch["exer_id"], batch["q_mask"])
        loss = criterion(predictions, batch["label"])

        if train_mode:
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            optimizer.step()
            if hasattr(model, "apply_clipper"):
                model.apply_clipper()

        batch_size = batch["label"].size(0)
        loss_sum += loss.item() * batch_size
        sample_count += batch_size
        all_labels.extend(batch["label"].detach().cpu().tolist())
        all_scores.extend(predictions.detach().cpu().tolist())

    mean_loss = loss_sum / max(sample_count, 1)
    return compute_metrics(all_labels, all_scores, mean_loss)


def evaluate(
    model: nn.Module,
    dataloader: Iterable[dict[str, torch.Tensor]],
    device: torch.device,
    criterion: nn.Module,
) -> Metrics:
    with torch.no_grad():
        return run_epoch(model, dataloader, device, criterion, optimizer=None)


def fit(
    model: nn.Module,
    loaders: dict[str, Iterable[dict[str, torch.Tensor]]],
    device: torch.device,
    epochs: int,
    lr: float,
    weight_decay: float,
    output_dir: str | Path,
    scheduler_patience: int | None = None,
    scheduler_factor: float = 0.5,
    min_lr: float = 1e-5,
    early_stop_patience: int | None = None,
) -> tuple[list[dict[str, float]], Path]:
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    optimizer = torch.optim.Adam(model.parameters(), lr=lr, weight_decay=weight_decay)
    scheduler = None
    if scheduler_patience is not None and scheduler_patience > 0:
        scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
            optimizer,
            mode="max",
            factor=scheduler_factor,
            patience=scheduler_patience,
            min_lr=min_lr,
        )
    criterion = nn.BCELoss()
    best_valid_auc = -1.0
    best_model_path = output_dir / "best_model.pt"
    history: list[dict[str, float]] = []
    stale_epochs = 0

    for epoch in range(1, epochs + 1):
        train_metrics = run_epoch(model, loaders["train"], device, criterion, optimizer=optimizer)
        valid_metrics = evaluate(model, loaders["valid"], device, criterion)
        current_lr = optimizer.param_groups[0]["lr"]

        epoch_log = {
            "epoch": epoch,
            "train_loss": train_metrics.loss,
            "train_auc": train_metrics.auc,
            "train_acc": train_metrics.accuracy,
            "valid_loss": valid_metrics.loss,
            "valid_auc": valid_metrics.auc,
            "valid_acc": valid_metrics.accuracy,
            "lr": current_lr,
        }
        history.append(epoch_log)
        print(
            f"Epoch {epoch:02d} | "
            f"lr={current_lr:.6f} | "
            f"train loss={train_metrics.loss:.4f} auc={train_metrics.auc:.4f} acc={train_metrics.accuracy:.4f} | "
            f"valid loss={valid_metrics.loss:.4f} auc={valid_metrics.auc:.4f} acc={valid_metrics.accuracy:.4f}"
        )

        if valid_metrics.auc > best_valid_auc:
            best_valid_auc = valid_metrics.auc
            stale_epochs = 0
            torch.save(model.state_dict(), best_model_path)
        else:
            stale_epochs += 1

        if scheduler is not None:
            scheduler.step(valid_metrics.auc)

        if early_stop_patience is not None and stale_epochs >= early_stop_patience:
            print(f"Early stopping at epoch {epoch} after {stale_epochs} stale epochs.")
            break

    return history, best_model_path
