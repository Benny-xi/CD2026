from __future__ import annotations

import torch
from torch import nn

class NoneNegClipper:
    def __call__(self, module: nn.Module) -> None:
        if hasattr(module, "weight"):
            weight = module.weight.data
            negative_part = torch.relu(-weight)
            weight.add_(negative_part)


class NeuralCD(nn.Module):
    def __init__(
        self,
        num_students: int,
        num_exercises: int,
        num_concepts: int,
        hidden_dim_1: int = 512,
        hidden_dim_2: int = 256,
        dropout: float = 0.5,
    ) -> None:
        super().__init__()
        self.student_emb = nn.Embedding(num_students, num_concepts)
        self.exercise_diff = nn.Embedding(num_exercises, num_concepts)
        self.exercise_disc = nn.Embedding(num_exercises, 1)
        self.prednet_full1 = nn.Linear(num_concepts, hidden_dim_1)
        self.drop_1 = nn.Dropout(p=dropout)
        self.prednet_full2 = nn.Linear(hidden_dim_1, hidden_dim_2)
        self.drop_2 = nn.Dropout(p=dropout)
        self.prednet_full3 = nn.Linear(hidden_dim_2, 1)

        self._reset_parameters()

    def _reset_parameters(self) -> None:
        for name, param in self.named_parameters():
            if "weight" in name:
                nn.init.xavier_normal_(param)
            elif "bias" in name:
                nn.init.zeros_(param)
        self.apply_clipper()

    def forward(
        self,
        stu_id: torch.Tensor,
        exer_id: torch.Tensor,
        q_mask: torch.Tensor,
    ) -> torch.Tensor:
        student_mastery = torch.sigmoid(self.student_emb(stu_id))
        exercise_difficulty = torch.sigmoid(self.exercise_diff(exer_id))
        exercise_discrimination = torch.sigmoid(self.exercise_disc(exer_id)) * 10.0

        x = exercise_discrimination * (student_mastery - exercise_difficulty) * q_mask
        x = self.drop_1(torch.sigmoid(self.prednet_full1(x)))
        x = self.drop_2(torch.sigmoid(self.prednet_full2(x)))
        prediction = torch.sigmoid(self.prednet_full3(x)).squeeze(-1)
        return prediction.clamp(1e-6, 1 - 1e-6)

    def apply_clipper(self) -> None:
        clipper = NoneNegClipper()
        self.prednet_full1.apply(clipper)
        self.prednet_full2.apply(clipper)
        self.prednet_full3.apply(clipper)
