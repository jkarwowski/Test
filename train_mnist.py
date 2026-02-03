from __future__ import annotations

import argparse
from pathlib import Path

from mnist.config import load_train_config
from mnist.git import ensure_clean_repo
from mnist.supervised import train_supervised, write_seed_results_csv
from mnist.train import resolve_device


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small model on MNIST.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mnist.yaml",
        help="Path to a YAML config file.",
    )
    parser.add_argument(
        "--force-run",
        action="store_true",
        help="Run even if the git working tree is dirty.",
    )
    args = parser.parse_args()

    ensure_clean_repo(args.force_run)

    cfg = load_train_config(Path(args.config))
    device = resolve_device(cfg.runtime.device)

    output_dir = Path(cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    results = train_supervised(cfg, device, output_dir, checkpoint_prefix="best", run_tag=None)
    output_path = output_dir / "output.csv"
    write_seed_results_csv(output_path, results)
    if results:
        print(f"results written to {output_path}")


if __name__ == "__main__":
    main()
