from __future__ import annotations

import argparse
from pathlib import Path

from robustness.q_noise import apply_noise_to_data_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Generate noisy cognitive diagnosis datasets by perturbing exercise-concept links.")
    parser.add_argument("--input-dir", type=str, required=True)
    parser.add_argument("--output-root", type=str, default="data/assist-09/robustness")
    parser.add_argument("--noise-types", nargs="+", default=["drop", "replace"])
    parser.add_argument("--ratios", nargs="+", type=float, default=[0.1, 0.2, 0.3])
    parser.add_argument("--seed", type=int, default=2026)
    parser.add_argument("--noisy-splits", nargs="+", default=["train.csv"])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    input_dir = Path(args.input_dir)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for noise_type in args.noise_types:
        for ratio in args.ratios:
            ratio_tag = f"{int(round(ratio * 100)):02d}"
            output_dir = output_root / f"{noise_type}_{ratio_tag}"
            apply_noise_to_data_dir(
                input_dir=input_dir,
                output_dir=output_dir,
                noise_type=noise_type,
                noise_ratio=ratio,
                seed=args.seed,
                noisy_splits=tuple(args.noisy_splits),
            )
            print(f"Generated {noise_type} noise at {ratio:.0%}: {output_dir}")


if __name__ == "__main__":
    main()
