from __future__ import annotations

from pathlib import Path

from torch.utils.data import DataLoader
from torchvision import datasets, transforms

from .config import DataConfig, TrainConfig


def make_dataloaders(
    data_cfg: DataConfig,
    train_cfg: TrainConfig,
    device_type: str,
) -> tuple[DataLoader, DataLoader]:
    transform = transforms.Compose(
        [
            transforms.ToTensor(),
            transforms.Normalize(data_cfg.mean, data_cfg.std),
        ]
    )
    data_dir = Path(data_cfg.data_dir)
    train_set = datasets.MNIST(root=data_dir, train=True, download=True, transform=transform)
    test_set = datasets.MNIST(root=data_dir, train=False, download=True, transform=transform)

    pin_memory = train_cfg.pin_memory and device_type == "cuda"
    train_loader = DataLoader(
        train_set,
        batch_size=train_cfg.batch_size,
        shuffle=True,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    test_loader = DataLoader(
        test_set,
        batch_size=train_cfg.batch_size,
        shuffle=False,
        num_workers=train_cfg.num_workers,
        pin_memory=pin_memory,
        drop_last=False,
    )
    return train_loader, test_loader
