from __future__ import annotations

import argparse
import subprocess
from pathlib import Path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run NeuralCD robustness experiments on noisy datasets.")
    parser.add_argument("--data-root", type=str, default="data/assist-09/robustness")
    parser.add_argument("--output-root", type=str, default="outputs/assist-09/robustness")
    parser.add_argument("--variants", nargs="+", default=["drop_10", "drop_20", "drop_30", "replace_10", "replace_20", "replace_30"])
    parser.add_argument("--python", type=str, default="python")
    parser.add_argument("--extra-args", nargs="*", default=[])
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    data_root = Path(args.data_root)
    output_root = Path(args.output_root)
    output_root.mkdir(parents=True, exist_ok=True)

    for variant in args.variants:
        data_dir = data_root / variant
        output_dir = output_root / variant
        command = [
            args.python,
            "train_neuralcd.py",
            "--data-dir",
            str(data_dir),
            "--output-dir",
            str(output_dir),
            *args.extra_args,
        ]
        print("Running:", " ".join(command))
        subprocess.run(command, check=True)


if __name__ == "__main__":
    main()
