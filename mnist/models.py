from __future__ import annotations

import torch
from torch import nn

from .config import CnnConfig, MlpConfig, ModelConfig


class SmallCNN(nn.Module):
    def __init__(self, cfg: CnnConfig) -> None:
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


class SmallMLP(nn.Module):
    def __init__(self, cfg: MlpConfig) -> None:
        super().__init__()
        layers: list[nn.Module] = [nn.Flatten()]
        in_features = 28 * 28
        for hidden in cfg.hidden_layers:
            layers.append(nn.Linear(in_features, hidden))
            layers.append(nn.ReLU(inplace=True))
            layers.append(nn.Dropout(cfg.dropout))
            in_features = hidden
        layers.append(nn.Linear(in_features, 10))
        self.net = nn.Sequential(*layers)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def build_model(cfg: ModelConfig) -> nn.Module:
    if cfg.type == "cnn":
        return SmallCNN(cfg)
    if cfg.type == "mlp":
        return SmallMLP(cfg)
    raise ValueError(f"Unknown model type '{cfg.type}'.")
