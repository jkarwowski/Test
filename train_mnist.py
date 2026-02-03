from __future__ import annotations

import argparse
import random
import time
from dataclasses import asdict, dataclass
from pathlib import Path

import torch
import wandb
import yaml
from torch import nn
from torch.utils.data import DataLoader
from torchvision import datasets, transforms


@dataclass(frozen=True)
class ModelConfig:
    conv_channels: tuple[int, int]
    hidden: int
    dropout: float


@dataclass(frozen=True)
class OptimConfig:
    name: str
    lr: float
    weight_decay: float


@dataclass(frozen=True)
class TrainConfig:
    batch_size: int
    epochs: int
    log_interval: int
    num_workers: int
    pin_memory: bool


@dataclass(frozen=True)
class DataConfig:
    data_dir: str
    mean: tuple[float, ...]
    std: tuple[float, ...]


@dataclass(frozen=True)
class RuntimeConfig:
    seed: int
    device: str
    output_dir: str
    save_best: bool


@dataclass(frozen=True)
class WandbConfig:
    project: str
    entity: str | None
    run_name: str | None
    mode: str


@dataclass(frozen=True)
class Config:
    model: ModelConfig
    optim: OptimConfig
    train: TrainConfig
    data: DataConfig
    runtime: RuntimeConfig
    wandb: WandbConfig


class SmallCNN(nn.Module):
    def __init__(self, cfg: ModelConfig) -> None:
        super().__init__()
        c1, c2 = cfg.conv_channels
        self.features = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=3, padding=1),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
            nn.Conv2d(c1, c2, kernel_size=3, padding=1),
            nn.BatchNorm2d(c2),
            nn.ReLU(inplace=True),
            nn.MaxPool2d(2),
        )
        self.classifier = nn.Sequential(
            nn.Flatten(),
            nn.Linear(c2 * 7 * 7, cfg.hidden),
            nn.ReLU(inplace=True),
            nn.Dropout(cfg.dropout),
            nn.Linear(cfg.hidden, 10),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x = self.features(x)
        return self.classifier(x)


def _load_config(path: Path) -> Config:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)

    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    model = raw["model"]
    conv_channels = tuple(model["conv_channels"])
    if len(conv_channels) != 2:
        raise ValueError("model.conv_channels must have length 2.")
    model_cfg = ModelConfig(
        conv_channels=conv_channels,
        hidden=int(model["hidden"]),
        dropout=float(model["dropout"]),
    )

    optim_cfg = OptimConfig(**raw["optim"])
    train_cfg = TrainConfig(**raw["train"])
    data = raw["data"]
    data_cfg = DataConfig(
        data_dir=str(data["data_dir"]),
        mean=tuple(data["mean"]),
        std=tuple(data["std"]),
    )
    runtime_cfg = RuntimeConfig(**raw["runtime"])
    wandb_cfg = WandbConfig(**raw["wandb"])

    return Config(
        model=model_cfg,
        optim=optim_cfg,
        train=train_cfg,
        data=data_cfg,
        runtime=runtime_cfg,
        wandb=wandb_cfg,
    )


def _set_seed(seed: int) -> None:
    random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def _resolve_device(name: str) -> torch.device:
    if name == "auto":
        if torch.cuda.is_available():
            return torch.device("cuda")
        if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
            return torch.device("mps")
        return torch.device("cpu")
    return torch.device(name)


def _make_dataloaders(cfg: Config, device: torch.device) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(cfg.data.mean, cfg.data.std),
        ]
    )
    data_dir = Path(cfg.data.data_dir)
    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    pin_memory = cfg.train.pin_memory and device.type == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=cfg.train.batch_size,
        shuffle=True,
        num_workers=cfg.train.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=cfg.train.batch_size,
        shuffle=False,
        num_workers=cfg.train.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, test_loader


def _make_optimizer(cfg: OptimConfig, model: nn.Module) -> torch.optim.Optimizer:
    name = cfg.name.lower()
    if name == "sgd":
        return torch.optim.SGD(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay, momentum=0.9)
    if name == "adam":
        return torch.optim.Adam(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    if name == "adamw":
        return torch.optim.AdamW(model.parameters(), lr=cfg.lr, weight_decay=cfg.weight_decay)
    raise ValueError(f"Unknown optimizer '{cfg.name}'.")


def _run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    criterion: nn.Module,
    device: torch.device,
    log_interval: int,
) -> tuple[float, float]:
    is_train = optimizer is not None
    model.train(is_train)
    total_loss = 0.0
    correct = 0
    total = 0

    for step, (images, targets) in enumerate(loader, start=1):
        images = images.to(device, non_blocking=True)
        targets = targets.to(device, non_blocking=True)

        if is_train:
            optimizer.zero_grad(set_to_none=True)

        outputs = model(images)
        loss = criterion(outputs, targets)

        if is_train:
            loss.backward()
            optimizer.step()

        batch_size = targets.size(0)
        total_loss += loss.item() * batch_size
        preds = outputs.argmax(dim=1)
        correct += (preds == targets).sum().item()
        total += batch_size

        if is_train and log_interval > 0 and step % log_interval == 0:
            print(f"step {step:04d}/{len(loader)} loss {loss.item():.4f}")

    avg_loss = total_loss / max(total, 1)
    accuracy = correct / max(total, 1)
    return avg_loss, accuracy


def main() -> None:
    parser = argparse.ArgumentParser(description="Train a small CNN on MNIST.")
    parser.add_argument(
        "--config",
        type=str,
        default="configs/mnist.yaml",
        help="Path to a YAML config file.",
    )
    args = parser.parse_args()

    cfg = _load_config(Path(args.config))
    _set_seed(cfg.runtime.seed)
    device = _resolve_device(cfg.runtime.device)

    output_dir = Path(cfg.runtime.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    checkpoint_path = output_dir / "best.pt"

    train_loader, test_loader = _make_dataloaders(cfg, device)

    model = SmallCNN(cfg.model).to(device)
    optimizer = _make_optimizer(cfg.optim, model)
    criterion = nn.CrossEntropyLoss()

    run = wandb.init(
        project=cfg.wandb.project,
        entity=cfg.wandb.entity,
        name=cfg.wandb.run_name,
        mode=cfg.wandb.mode,
        config=asdict(cfg),
    )

    best_acc = 0.0
    start = time.time()

    for epoch in range(1, cfg.train.epochs + 1):
        train_loss, train_acc = _run_epoch(
            model,
            train_loader,
            optimizer,
            criterion,
            device,
            cfg.train.log_interval,
        )
        test_loss, test_acc = _run_epoch(
            model,
            test_loader,
            None,
            criterion,
            device,
            cfg.train.log_interval,
        )
        elapsed = time.time() - start
        metrics = {
            "epoch": epoch,
            "train/loss": train_loss,
            "train/acc": train_acc,
            "test/loss": test_loss,
            "test/acc": test_acc,
            "time/elapsed_s": elapsed,
        }
        run.log(metrics, step=epoch)

        print(
            " ".join(
                [
                    f"epoch {epoch:02d}/{cfg.train.epochs:02d}",
                    f"train_loss={train_loss:.4f}",
                    f"train_acc={train_acc:.3f}",
                    f"test_loss={test_loss:.4f}",
                    f"test_acc={test_acc:.3f}",
                    f"time={elapsed:.1f}s",
                ]
            )
        )

        if cfg.runtime.save_best and test_acc >= best_acc:
            best_acc = test_acc
            torch.save({"model": model.state_dict(), "epoch": epoch, "test_acc": test_acc}, checkpoint_path)
            run.log({"best/test_acc": best_acc}, step=epoch)

    if cfg.runtime.save_best:
        print(f"best checkpoint saved to {checkpoint_path}")

    run.finish()


if __name__ == "__main__":
    main()
