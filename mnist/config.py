from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Literal

import yaml


@dataclass(frozen=True)
class CnnConfig:
    type: Literal["cnn"]
    conv_channels: tuple[int, int]
    hidden: int
    dropout: float


@dataclass(frozen=True)
class MlpConfig:
    type: Literal["mlp"]
    hidden_layers: tuple[int, ...]
    dropout: float


ModelConfig = CnnConfig | MlpConfig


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
    seeds: list[int]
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
class TrainExperimentConfig:
    model: ModelConfig
    optim: OptimConfig
    train: TrainConfig
    data: DataConfig
    runtime: RuntimeConfig
    wandb: WandbConfig


@dataclass(frozen=True)
class DistillConfig:
    alpha_values: list[float]
    temperature_values: list[float]


@dataclass(frozen=True)
class ModelTrainConfig:
    model: ModelConfig
    optim: OptimConfig
    train: TrainConfig


@dataclass(frozen=True)
class DistillExperimentConfig:
    teacher: ModelTrainConfig
    student: ModelTrainConfig
    distill: DistillConfig
    data: DataConfig
    runtime: RuntimeConfig
    wandb: WandbConfig
    teacher_checkpoint: str


def _parse_model(model: dict) -> ModelConfig:
    model_type = str(model["type"]).lower()
    if model_type == "cnn":
        conv_channels = tuple(int(v) for v in model["conv_channels"])
        if len(conv_channels) != 2:
            raise ValueError("model.conv_channels must have length 2.")
        return CnnConfig(
            type="cnn",
            conv_channels=conv_channels,
            hidden=int(model["hidden"]),
            dropout=float(model["dropout"]),
        )
    if model_type == "mlp":
        hidden_layers = tuple(int(v) for v in model["hidden_layers"])
        if len(hidden_layers) < 1:
            raise ValueError("model.hidden_layers must have at least one layer.")
        return MlpConfig(
            type="mlp",
            hidden_layers=hidden_layers,
            dropout=float(model["dropout"]),
        )
    raise ValueError(f"Unknown model type '{model_type}'.")


def _parse_optim(cfg: dict) -> OptimConfig:
    return OptimConfig(
        name=str(cfg["name"]),
        lr=float(cfg["lr"]),
        weight_decay=float(cfg["weight_decay"]),
    )


def _parse_train(cfg: dict) -> TrainConfig:
    return TrainConfig(
        batch_size=int(cfg["batch_size"]),
        epochs=int(cfg["epochs"]),
        log_interval=int(cfg["log_interval"]),
        num_workers=int(cfg["num_workers"]),
        pin_memory=bool(cfg["pin_memory"]),
    )


def _parse_data(cfg: dict) -> DataConfig:
    return DataConfig(
        data_dir=str(cfg["data_dir"]),
        mean=tuple(float(v) for v in cfg["mean"]),
        std=tuple(float(v) for v in cfg["std"]),
    )


def _parse_runtime(cfg: dict) -> RuntimeConfig:
    return RuntimeConfig(
        seeds=[int(v) for v in cfg["seeds"]],
        device=str(cfg["device"]),
        output_dir=str(cfg["output_dir"]),
        save_best=bool(cfg["save_best"]),
    )


def _parse_wandb(cfg: dict) -> WandbConfig:
    return WandbConfig(
        project=str(cfg["project"]),
        entity=cfg["entity"],
        run_name=cfg["run_name"],
        mode=str(cfg["mode"]),
    )


def load_train_config(path: Path) -> TrainExperimentConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    return TrainExperimentConfig(
        model=_parse_model(raw["model"]),
        optim=_parse_optim(raw["optim"]),
        train=_parse_train(raw["train"]),
        data=_parse_data(raw["data"]),
        runtime=_parse_runtime(raw["runtime"]),
        wandb=_parse_wandb(raw["wandb"]),
    )


def load_distill_config(path: Path) -> DistillExperimentConfig:
    with path.open("r", encoding="utf-8") as f:
        raw = yaml.safe_load(f)
    if not isinstance(raw, dict):
        raise ValueError("Config root must be a mapping.")

    teacher = raw["teacher"]
    student = raw["student"]

    return DistillExperimentConfig(
        teacher=ModelTrainConfig(
            model=_parse_model(teacher["model"]),
            optim=_parse_optim(teacher["optim"]),
            train=_parse_train(teacher["train"]),
        ),
        student=ModelTrainConfig(
            model=_parse_model(student["model"]),
            optim=_parse_optim(student["optim"]),
            train=_parse_train(student["train"]),
        ),
        distill=DistillConfig(
            alpha_values=[float(v) for v in raw["distill"]["alpha_values"]],
            temperature_values=[float(v) for v in raw["distill"]["temperature_values"]],
        ),
        data=_parse_data(raw["data"]),
        runtime=_parse_runtime(raw["runtime"]),
        wandb=_parse_wandb(raw["wandb"]),
        teacher_checkpoint=str(raw["teacher_checkpoint"]),
    )
