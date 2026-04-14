from __future__ import annotations

import random
from pathlib import Path

import pandas as pd

from neuralcd.data import parse_cpt_seq


def format_cpt_seq(concept_ids: list[int]) -> str:
    return ",".join(str(concept_id) for concept_id in concept_ids)


def load_q_map(q_matrix_path: str | Path) -> dict[int, list[int]]:
    q_matrix = pd.read_csv(q_matrix_path)
    q_map: dict[int, list[int]] = {}
    for row in q_matrix.itertuples(index=False):
        q_map[int(row.exer_id)] = sorted(parse_cpt_seq(row.cpt_seq))
    return q_map


def build_noisy_q_map(
    q_map: dict[int, list[int]],
    num_concepts: int,
    noise_type: str,
    noise_ratio: float,
    seed: int,
) -> dict[int, list[int]]:
    if noise_type not in {"drop", "replace", "add", "mixed"}:
        raise ValueError(f"Unsupported noise_type: {noise_type}")
    if not 0.0 <= noise_ratio <= 1.0:
        raise ValueError("noise_ratio must be in [0, 1].")

    rng = random.Random(seed)
    noisy_q_map = {exer_id: list(concept_ids) for exer_id, concept_ids in q_map.items()}
    concept_universe = list(range(num_concepts))

    positive_edges = [(exer_id, concept_id) for exer_id, concept_ids in q_map.items() for concept_id in concept_ids]
    edge_budget = int(round(len(positive_edges) * noise_ratio))
    edge_budget = min(edge_budget, len(positive_edges))

    if noise_type == "drop":
        selected_edges = rng.sample(positive_edges, edge_budget)
        for exer_id, concept_id in selected_edges:
            concepts = noisy_q_map[exer_id]
            if concept_id in concepts:
                concepts.remove(concept_id)

    elif noise_type == "replace":
        selected_edges = rng.sample(positive_edges, edge_budget)
        for exer_id, concept_id in selected_edges:
            concepts = noisy_q_map[exer_id]
            if concept_id not in concepts:
                continue
            candidates = [candidate for candidate in concept_universe if candidate not in concepts]
            if not candidates:
                continue
            replacement = rng.choice(candidates)
            concepts[concepts.index(concept_id)] = replacement
            noisy_q_map[exer_id] = sorted(set(concepts))

    elif noise_type == "add":
        exercises = list(noisy_q_map.keys())
        additions = 0
        max_trials = max(edge_budget * 10, 1)
        trials = 0
        while additions < edge_budget and trials < max_trials:
            trials += 1
            exer_id = rng.choice(exercises)
            concepts = noisy_q_map[exer_id]
            candidates = [candidate for candidate in concept_universe if candidate not in concepts]
            if not candidates:
                continue
            concepts.append(rng.choice(candidates))
            noisy_q_map[exer_id] = sorted(set(concepts))
            additions += 1

    else:
        drop_budget = edge_budget // 2
        replace_budget = edge_budget - drop_budget
        noisy_q_map = build_noisy_q_map(noisy_q_map, num_concepts, "drop", drop_budget / max(len(positive_edges), 1), seed)
        noisy_q_map = build_noisy_q_map(noisy_q_map, num_concepts, "replace", replace_budget / max(len(positive_edges), 1), seed + 1)

    if noise_type != "drop":
        for exer_id, concept_ids in noisy_q_map.items():
            if not concept_ids:
                fallback_candidates = [candidate for candidate in concept_universe if candidate not in q_map[exer_id]]
                if fallback_candidates:
                    noisy_q_map[exer_id] = [rng.choice(fallback_candidates)]
                else:
                    noisy_q_map[exer_id] = [q_map[exer_id][0]]

    return {exer_id: sorted(concept_ids) for exer_id, concept_ids in noisy_q_map.items()}


def apply_noise_to_frame(frame: pd.DataFrame, noisy_q_map: dict[int, list[int]]) -> pd.DataFrame:
    noisy_frame = frame.copy()
    noisy_frame["cpt_seq"] = noisy_frame["exer_id"].map(
        lambda exer_id: format_cpt_seq(noisy_q_map[int(exer_id)])
    )
    return noisy_frame


def apply_noise_to_data_dir(
    input_dir: str | Path,
    output_dir: str | Path,
    noise_type: str,
    noise_ratio: float,
    seed: int = 2026,
    noisy_splits: tuple[str, ...] = ("train.csv",),
) -> Path:
    input_dir = Path(input_dir)
    output_dir = Path(output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    q_map = load_q_map(input_dir / "Q_matrix.csv")
    num_concepts = max(concept_id for concepts in q_map.values() for concept_id in concepts) + 1
    noisy_q_map = build_noisy_q_map(
        q_map=q_map,
        num_concepts=num_concepts,
        noise_type=noise_type,
        noise_ratio=noise_ratio,
        seed=seed,
    )

    all_splits = ("train.csv", "valid.csv", "test.csv", "data.csv")
    noisy_split_set = set(noisy_splits)

    for split in all_splits:
        frame = pd.read_csv(input_dir / split)
        output_frame = apply_noise_to_frame(frame, noisy_q_map) if split in noisy_split_set else frame
        output_frame.to_csv(output_dir / split, index=False)

    q_matrix = pd.DataFrame(
        {
            "exer_id": sorted(noisy_q_map),
            "cpt_seq": [format_cpt_seq(noisy_q_map[exer_id]) for exer_id in sorted(noisy_q_map)],
        }
    )
    q_matrix.to_csv(output_dir / "Q_matrix.csv", index=False)

    metadata = pd.DataFrame(
        [
            {
                "noise_type": noise_type,
                "noise_ratio": noise_ratio,
                "seed": seed,
                "num_exercises": len(noisy_q_map),
                "num_concepts": num_concepts,
                "noisy_splits": ",".join(noisy_splits),
            }
        ]
    )
    metadata.to_csv(output_dir / "noise_meta.csv", index=False)
    return output_dir
