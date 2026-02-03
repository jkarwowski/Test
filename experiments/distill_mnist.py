from __future__ import annotations

import sys
from pathlib import Path

if __package__ is None or __package__ == "":
    sys.path.append(str(Path(__file__).resolve().parents[1]))

import argparse
import time
from dataclasses import asdict

import torch
import torch.nn.functional as F
import wandb
from torch import nn
from torch.utils.data import DataLoader

from mnist.config import DistillConfig, load_distill_config
from mnist.data import make_dataloaders
from mnist.git import ensure_clean_repo
from mnist.models import build_model
from mnist.train import make_optimizer, resolve_device, run_epoch, set_seed


def distill_epoch(
    student: nn.Module,
    teacher: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer,
    device: torch.device,
    distill: DistillConfig,
    temperature: float,
    alpha: float,
    log_interval: int,
) -> tuple[float, float, float, float]:
    student.train()
    teacher.eval()

    total_loss = 0.0
    total_soft = 0.0
    total_hard = 0.0
    correct = 0
    total = 0

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        optimizer.zero_grad(set_to_none=True)

        with torch.no_grad():
            teacher_logits = teacher(images)
            teacher_log_probs = F.log_softmax(teacher_logits / temperature, dim=1)

        student_logits = student(images)
        student_log_probs = F.log_softmax(student_logits / temperature, dim=1)

        soft_loss = (
            F.kl_div(student_log_probs, teacher_log_probs, log_target=True, reduction="batchmean")
            * (temperature**2)
        )
        hard_loss = F.cross_entropy(student_logits, targets)

        loss = alpha * soft_loss + (1.0 - alpha) * hard_loss
        loss.backward()
        optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        total_soft += soft_loss.item() * batch_size
        total_hard += hard_loss.item() * batch_size

        preds = student_logits.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

        if log_interval > 0 and step % log_interval == 0:
            print(f"step {step:04d}/{len(loader)} loss {loss.item():.4f}")

    avg_loss = total_loss / max(total, 1)
    avg_soft = total_soft / max(total, 1)
    avg_hard = total_hard / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy, avg_soft, avg_hard


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a CNN teacher and distill an MLP student on MNIST.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mnist_distill.yaml",
        help="Path to a YAML config file.",
    )
    parser.add_argument(
        "--teacher-checkpoint",
        type=str,
        default=None,
        help="Optional path (or template with {seed}) to a trained teacher checkpoint.",
    )
    parser.add_argument(
        "--force-run",
        action="store_true",
        help="Run even if the git working tree is dirty.",
    )
    args = parser.parse_args()

    ensure_clean_repo(args.force_run)

    cfg = load_distill_config(Path(args.config))
    device = resolve_device(cfg.runtime.device)

    output_dir = Path(cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    results: list[dict[str, float | int | str]] = []

    for seed in cfg.runtime.seeds:
        set_seed(seed)
        teacher_test_loader = make_dataloaders(cfg.data, cfg.teacher.train, device.type)[1]
        student_train_loader, student_test_loader = make_dataloaders(cfg.data, cfg.student.train, device.type)

        checkpoint_template = args.teacher_checkpoint or cfg.teacher_checkpoint
        checkpoint_path = Path(checkpoint_template.format(seed=seed))
        if not checkpoint_path.exists():
            raise FileNotFoundError(f"Teacher checkpoint not found: {checkpoint_path}")

        teacher = build_model(cfg.teacher.model).to(device)
        checkpoint = torch.load(checkpoint_path, map_location=device)
        state_dict = checkpoint.get("model", checkpoint)
        teacher.load_state_dict(state_dict)

        for param in teacher.parameters():
            param.requires_grad_(False)
        teacher.eval()

        teacher_criterion = nn.CrossEntropyLoss()
        teacher_start = time.time()
        _, teacher_test_acc = run_epoch(
            teacher,
            teacher_test_loader,
            None,
            teacher_criterion,
            device,
            cfg.teacher.train.log_interval,
        )
        teacher_time = time.time() - teacher_start
        best_teacher_acc = teacher_test_acc

        for temperature in cfg.distill.temperature_values:
            for alpha in cfg.distill.alpha_values:
                student = build_model(cfg.student.model).to(device)
                student_optim = make_optimizer(cfg.student.optim, student)
                student_criterion = nn.CrossEntropyLoss()

                student_name = cfg.wandb.run_name
                if student_name:
                    student_name = f"{student_name}-student-seed{seed}-temp{temperature:g}-alpha{alpha:g}"

                student_run = wandb.init(
                    project=cfg.wandb.project,
                    entity=cfg.wandb.entity,
                    name=student_name,
                    mode=cfg.wandb.mode,
                    config={
                        **asdict(cfg),
                        "runtime": {**asdict(cfg.runtime), "seed": seed},
                        "phase": "student",
                        "distill": {**asdict(cfg.distill), "alpha": alpha, "temperature": temperature},
                    },
                )

                best_student_acc = 0.0
                final_student_train_acc = 0.0
                final_student_test_acc = 0.0
                start = time.time()

                for epoch in range(1, cfg.student.train.epochs + 1):
                    train_loss, train_acc, soft_loss, hard_loss = distill_epoch(
                        student,
                        teacher,
                        student_train_loader,
                        student_optim,
                        device,
                        cfg.distill,
                        temperature,
                        alpha,
                        cfg.student.train.log_interval,
                    )
                    test_loss, test_acc = run_epoch(
                        student,
                        student_test_loader,
                        None,
                        student_criterion,
                        device,
                        cfg.student.train.log_interval,
                    )
                    elapsed = time.time() - start

                    student_run.log(
                        {
                            "epoch": epoch,
                            "alpha": alpha,
                            "temperature": temperature,
                            "train/loss": train_loss,
                            "train/acc": train_acc,
                            "train/soft_loss": soft_loss,
                            "train/hard_loss": hard_loss,
                            "test/loss": test_loss,
                            "test/acc": test_acc,
                            "time/elapsed_s": elapsed,
                        },
                        step=epoch,
                    )

                    print(
                        " ".join(
                            [
                                f"student seed {seed}",
                                f"temp {temperature:g}",
                                f"alpha {alpha:g}",
                                f"epoch {epoch:02d}/{cfg.student.train.epochs:02d}",
                                f"train_loss={train_loss:.4f}",
                                f"train_acc={train_acc:.3f}",
                                f"test_loss={test_loss:.4f}",
                                f"test_acc={test_acc:.3f}",
                                f"time={elapsed:.1f}s",
                            ]
                        )
                    )

                    final_student_train_acc = train_acc
                    final_student_test_acc = test_acc

                    if cfg.runtime.save_best and test_acc >= best_student_acc:
                        best_student_acc = test_acc
                        checkpoint_path = output_dir / f"student-best-seed{seed}-temp{temperature:g}-alpha{alpha:g}.pt"
                        torch.save(
                            {"model": student.state_dict(), "epoch": epoch, "test_acc": test_acc},
                            checkpoint_path,
                        )
                        student_run.log({"best/test_acc": best_student_acc}, step=epoch)

                student_time = time.time() - start
                student_run.finish()

                results.append(
                    {
                        "seed": seed,
                        "alpha": alpha,
                        "temperature": temperature,
                        "teacher_best_test_acc": best_teacher_acc,
                        "student_best_test_acc": best_student_acc,
                        "student_final_test_acc": final_student_test_acc,
                        "student_final_train_acc": final_student_train_acc,
                        "teacher_time_s": teacher_time,
                        "student_time_s": student_time,
                    }
                )

    output_path = output_dir / "output.csv"
    if results:
        with output_path.open("w", encoding="utf-8") as f:
            f.write(
                "seed,temperature,alpha,teacher_best_test_acc,student_best_test_acc,student_final_test_acc,student_final_train_acc,teacher_time_s,student_time_s\n"
            )
            for row in results:
                f.write(
                    f"{row['seed']},{row['temperature']:.4f},{row['alpha']:.4f},{row['teacher_best_test_acc']:.6f},{row['student_best_test_acc']:.6f},{row['student_final_test_acc']:.6f},{row['student_final_train_acc']:.6f},{row['teacher_time_s']:.2f},{row['student_time_s']:.2f}\n"
                )

            for temperature in cfg.distill.temperature_values:
                for alpha in cfg.distill.alpha_values:
                    combo_rows = [r for r in results if r["alpha"] == alpha and r["temperature"] == temperature]
                    if not combo_rows:
                        continue
                    avg_teacher = sum(r["teacher_best_test_acc"] for r in combo_rows) / len(combo_rows)
                    avg_student = sum(r["student_best_test_acc"] for r in combo_rows) / len(combo_rows)
                    avg_final = sum(r["student_final_test_acc"] for r in combo_rows) / len(combo_rows)
                    avg_train = sum(r["student_final_train_acc"] for r in combo_rows) / len(combo_rows)
                    avg_teacher_time = sum(r["teacher_time_s"] for r in combo_rows) / len(combo_rows)
                    avg_student_time = sum(r["student_time_s"] for r in combo_rows) / len(combo_rows)
                    f.write(
                        f"avg,{temperature:.4f},{alpha:.4f},{avg_teacher:.6f},{avg_student:.6f},{avg_final:.6f},{avg_train:.6f},{avg_teacher_time:.2f},{avg_student_time:.2f}\n"
                    )

        print(f"results written to {output_path}")


if __name__ == "__main__":
    main()
