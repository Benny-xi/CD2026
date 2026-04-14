from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import pandas as pd
import torch
from torch.utils.data import DataLoader, Dataset


def parse_cpt_seq(raw_value: object) -> list[int]:
    if pd.isna(raw_value):
        return []
    text = str(raw_value).strip()
    if not text:
        return []
    if text.startswith("[") and text.endswith("]"):
        text = text[1:-1]
    parts = [part.strip() for part in text.split(",") if part.strip()]
    return [int(part) for part in parts]


class CognitiveDiagnosisDataset(Dataset):
    def __init__(self, csv_path: str | Path) -> None:
        self.csv_path = Path(csv_path)
        self.frame = pd.read_csv(self.csv_path)
        self.student_ids = self.frame["stu_id"].astype(int).tolist()
        self.exercise_ids = self.frame["exer_id"].astype(int).tolist()
        self.labels = self.frame["label"].astype(float).tolist()
        self.concept_ids = [parse_cpt_seq(value) for value in self.frame["cpt_seq"]]

    def __len__(self) -> int:
        return len(self.frame)

    def __getitem__(self, index: int) -> dict[str, object]:
        return {
            "stu_id": self.student_ids[index],
            "exer_id": self.exercise_ids[index],
            "concept_ids": self.concept_ids[index],
            "label": self.labels[index],
        }


def collate_fn(num_concepts: int):
    def _collate(batch: list[dict[str, object]]) -> dict[str, torch.Tensor]:
        stu_id = torch.tensor([item["stu_id"] for item in batch], dtype=torch.long)
        exer_id = torch.tensor([item["exer_id"] for item in batch], dtype=torch.long)
        label = torch.tensor([item["label"] for item in batch], dtype=torch.float32)
        q_mask = torch.zeros((len(batch), num_concepts), dtype=torch.float32)

        for row_idx, item in enumerate(batch):
            concept_ids = item["concept_ids"]
            if concept_ids:
                q_mask[row_idx, concept_ids] = 1.0

        return {
            "stu_id": stu_id,
            "exer_id": exer_id,
            "q_mask": q_mask,
            "label": label,
        }

    return _collate


@dataclass
class DatasetStats:
    num_students: int
    num_exercises: int
    num_concepts: int


def infer_dataset_stats(data_dir: str | Path) -> DatasetStats:
    data_dir = Path(data_dir)
    frames = [pd.read_csv(data_dir / split) for split in ("train.csv", "valid.csv", "test.csv")]

    max_student = max(int(frame["stu_id"].max()) for frame in frames)
    max_exercise = max(int(frame["exer_id"].max()) for frame in frames)
    max_concept = -1
    for frame in frames:
        for value in frame["cpt_seq"]:
            concept_ids = parse_cpt_seq(value)
            if concept_ids:
                max_concept = max(max_concept, max(concept_ids))

    return DatasetStats(
        num_students=max_student + 1,
        num_exercises=max_exercise + 1,
        num_concepts=max_concept + 1,
    )


def build_dataloaders(
    data_dir: str | Path,
    batch_size: int,
    num_concepts: int,
    num_workers: int = 0,
) -> dict[str, DataLoader]:
    data_dir = Path(data_dir)
    datasets = {
        "train": CognitiveDiagnosisDataset(data_dir / "train.csv"),
        "valid": CognitiveDiagnosisDataset(data_dir / "valid.csv"),
        "test": CognitiveDiagnosisDataset(data_dir / "test.csv"),
    }

    return {
        split: DataLoader(
            dataset,
            batch_size=batch_size,
            shuffle=(split == "train"),
            num_workers=num_workers,
            collate_fn=collate_fn(num_concepts),
        )
        for split, dataset in datasets.items()
    }
