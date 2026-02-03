from __future__ import annotations

import time
from dataclasses import asdict
from pathlib import Path

import torch
import wandb
from torch import nn

from .config import TrainExperimentConfig
from .data import make_dataloaders
from .models import build_model
from .train import make_optimizer, run_epoch, set_seed


def _build_run_name(base: str | None, tag: str | None, seed: int) -> str | None:
    parts = [part for part in (base, tag, f"seed{seed}") if part]
    return "-".join(parts) if parts else None


def train_supervised(
    cfg: TrainExperimentConfig,
    device: torch.device,
    output_dir: Path,
    checkpoint_prefix: str = "best",
    run_tag: str | None = None,
) -> list[dict[str, float | int | str]]:
    results: list[dict[str, float | int | str]] = []

    for seed in cfg.runtime.seeds:
        set_seed(seed)
        train_loader, test_loader = make_dataloaders(cfg.data, cfg.train, device.type)
        model = build_model(cfg.model).to(device)
        optimizer = make_optimizer(cfg.optim, model)
        criterion = nn.CrossEntropyLoss()

        run_name = _build_run_name(cfg.wandb.run_name, run_tag, seed)
        run = wandb.init(
            project=cfg.wandb.project,
            entity=cfg.wandb.entity,
            name=run_name,
            mode=cfg.wandb.mode,
            config={**asdict(cfg), "runtime": {**asdict(cfg.runtime), "seed": seed}},
        )

        best_acc = 0.0
        final_train_acc = 0.0
        final_test_acc = 0.0
        start = time.time()

        for epoch in range(1, cfg.train.epochs + 1):
            train_loss, train_acc = run_epoch(
                model,
                train_loader,
                optimizer,
                criterion,
                device,
                cfg.train.log_interval,
            )
            test_loss, test_acc = run_epoch(
                model,
                test_loader,
                None,
                criterion,
                device,
                cfg.train.log_interval,
            )
            elapsed = time.time() - start

            run.log(
                {
                    "epoch": epoch,
                    "train/loss": train_loss,
                    "train/acc": train_acc,
                    "test/loss": test_loss,
                    "test/acc": test_acc,
                    "time/elapsed_s": elapsed,
                },
                step=epoch,
            )

            print(
                " ".join(
                    [
                        f"seed {seed}",
                        f"epoch {epoch:02d}/{cfg.train.epochs:02d}",
                        f"train_loss={train_loss:.4f}",
                        f"train_acc={train_acc:.3f}",
                        f"test_loss={test_loss:.4f}",
                        f"test_acc={test_acc:.3f}",
                        f"time={elapsed:.1f}s",
                    ]
                )
            )

            final_train_acc = train_acc
            final_test_acc = test_acc

            if cfg.runtime.save_best and test_acc >= best_acc:
                best_acc = test_acc
                checkpoint_path = output_dir / f"{checkpoint_prefix}-seed{seed}.pt"
                torch.save({"model": model.state_dict(), "epoch": epoch, "test_acc": test_acc}, checkpoint_path)
                run.log({"best/test_acc": best_acc}, step=epoch)

        run.finish()

        results.append(
            {
                "seed": seed,
                "best_test_acc": best_acc,
                "final_test_acc": final_test_acc,
                "final_train_acc": final_train_acc,
                "time_s": time.time() - start,
            }
        )

    return results


def write_seed_results_csv(output_path: Path, results: list[dict[str, float | int | str]]) -> None:
    if not results:
        return

    avg_best = sum(r["best_test_acc"] for r in results) / len(results)
    avg_final = sum(r["final_test_acc"] for r in results) / len(results)
    avg_train = sum(r["final_train_acc"] for r in results) / len(results)
    avg_time = sum(r["time_s"] for r in results) / len(results)

    with output_path.open("w", encoding="utf-8") as f:
        f.write("seed,best_test_acc,final_test_acc,final_train_acc,time_s\n")
        for row in results:
            f.write(
                f"{row['seed']},{row['best_test_acc']:.6f},{row['final_test_acc']:.6f},{row['final_train_acc']:.6f},{row['time_s']:.2f}\n"
            )
        f.write(f"avg,{avg_best:.6f},{avg_final:.6f},{avg_train:.6f},{avg_time:.2f}\n")
