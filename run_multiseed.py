"""Chạy toàn bộ thí nghiệm nhiều seed và tổng hợp kết quả."""

from __future__ import annotations

import argparse
import os
import subprocess
import sys
from pathlib import Path


def run_command(command: list[str], summary_path: Path, skip_existing: bool) -> None:
    if skip_existing and summary_path.exists():
        print(f"Bỏ qua vì đã có kết quả: {summary_path}")
        return
    print("\n$ " + " ".join(command), flush=True)
    subprocess.run(command, check=True)


def main() -> None:
    project_dir = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description="Chạy thí nghiệm FER-2013 với nhiều seed")
    parser.add_argument("--seeds", nargs="+", type=int, default=[42, 123, 2026])
    parser.add_argument("--device", choices=["auto", "cpu", "cuda", "mps"], default="auto")
    parser.add_argument("--data", type=Path, default=project_dir / "data/fer2013_full.npz")
    parser.add_argument("--output-root", type=Path, default=project_dir / "results/multiseed")
    parser.add_argument("--stage", choices=["all", "baselines", "resnet"], default="all")
    parser.add_argument("--skip-existing", action=argparse.BooleanOptionalAction, default=True)
    args = parser.parse_args()

    python = sys.executable
    env = os.environ.copy()
    env.setdefault("MPLCONFIGDIR", str(project_dir / ".cache/matplotlib"))
    env.setdefault("TORCH_HOME", str(project_dir / ".cache/torch"))
    Path(env["MPLCONFIGDIR"]).mkdir(parents=True, exist_ok=True)
    Path(env["TORCH_HOME"]).mkdir(parents=True, exist_ok=True)

    original_env = os.environ.copy()
    os.environ.update(env)
    try:
        for seed in args.seeds:
            if args.stage in ("all", "baselines"):
                output = args.output_root / "baselines_weighted" / f"seed_{seed}"
                command = [
                    python,
                    str(project_dir / "train_compare.py"),
                    "--data", str(args.data),
                    "--models", "softmax", "mlp", "cnn",
                    "--epochs", "20",
                    "--batch-size", "64",
                    "--seed", str(seed),
                    "--device", args.device,
                    "--clahe", "--standardize", "--augment", "--class-weight",
                    "--output-dir", str(output),
                ]
                run_command(command, output / "summary.json", args.skip_existing)

            if args.stage in ("all", "resnet"):
                for class_weight in (True, False):
                    variant = "resnet18_weighted" if class_weight else "resnet18_unweighted"
                    output = args.output_root / variant / f"seed_{seed}"
                    command = [
                        python,
                        str(project_dir / "train_resnet.py"),
                        "--data", str(args.data),
                        "--output-dir", str(output),
                        "--image-size", "112",
                        "--batch-size", "128",
                        "--head-epochs", "2",
                        "--fine-tune-epochs", "10",
                        "--seed", str(seed),
                        "--device", args.device,
                        "--class-weight" if class_weight else "--no-class-weight",
                    ]
                    run_command(command, output / "summary.json", args.skip_existing)

        subprocess.run(
            [python, str(project_dir / "aggregate_results.py"), "--root", str(args.output_root)],
            check=True,
        )
    finally:
        os.environ.clear()
        os.environ.update(original_env)


if __name__ == "__main__":
    main()
