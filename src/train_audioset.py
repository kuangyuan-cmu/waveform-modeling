"""Training entrypoint for scaling SaShiMi to AudioSet with PyTorch Lightning + W&B."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
from typing import Any, Dict, Optional

import torch

# Set torch float32 matmul precision to 'medium' for Tensor Core acceleration on A100
torch.set_float32_matmul_precision('medium')

import pytorch_lightning as pl
import yaml
from pytorch_lightning.callbacks import LearningRateMonitor, ModelCheckpoint
from pytorch_lightning.loggers import WandbLogger

from src.data.audioset import AudioSetDataConfig, AudioSetDataModule
from src.models.sashimi_module import (
    OptimizerConfig,
    SashimiBackboneConfig,
    SashimiLightningModule,
)


def _load_config(path: Path) -> Dict[str, Any]:
    with path.open("r") as fp:
        return yaml.safe_load(fp)


def _build_datamodule(cfg: Dict[str, Any]) -> AudioSetDataModule:
    data_cfg = dict(cfg)
    batch_size = data_cfg.pop("batch_size")
    num_workers = data_cfg.pop("num_workers", 0)
    pin_memory = data_cfg.pop("pin_memory", False)
    prefetch_factor = data_cfg.pop("prefetch_factor", None)

    module_cfg = AudioSetDataConfig(**data_cfg)
    return AudioSetDataModule(
        module_cfg,
        batch_size=batch_size,
        num_workers=num_workers,
        pin_memory=pin_memory,
        prefetch_factor=prefetch_factor,
    )


def _build_model(cfg: Dict[str, Any], opt_cfg: Dict[str, Any]) -> SashimiLightningModule:
    backbone_cfg = SashimiBackboneConfig(**cfg.get("backbone", {}))
    optimizer_cfg = OptimizerConfig(**opt_cfg)
    return SashimiLightningModule(
        vocab_size=cfg.get("vocab_size", 256),
        backbone=backbone_cfg,
        optimizer=optimizer_cfg,
        label_smoothing=cfg.get("label_smoothing", 0.0),
    )


def _setup_logger(logging_cfg: Dict[str, Any]) -> Optional[WandbLogger]:
    wandb_cfg = logging_cfg.get("wandb")
    if not wandb_cfg:
        return None

    mode = wandb_cfg.get("mode", "online")
    if mode == "disabled":
        os.environ["WANDB_MODE"] = "disabled"
        return None

    os.environ["WANDB_MODE"] = mode
    logger = WandbLogger(
        project=wandb_cfg.get("project", "audioset-sashimi"),
        name=wandb_cfg.get("run_name"),
        entity=wandb_cfg.get("entity"),
        tags=wandb_cfg.get("tags"),
        save_dir=wandb_cfg.get("save_dir"),
    )
    return logger


def main(config_path: Path, resume_from: Optional[str], fast_dev_run: bool) -> None:
    config = _load_config(config_path)
    pl.seed_everything(config.get("seed", 42), workers=True)

    datamodule = _build_datamodule(config["dataset"])
    model = _build_model(config["model"], config["optimizer"])

    logger = _setup_logger(config.get("logging", {}))

    callbacks = []
    checkpoint_cfg = config.get("checkpoint", {})
    if checkpoint_cfg:
        dirpath = Path(checkpoint_cfg.get("dirpath", "checkpoints"))
        dirpath.mkdir(parents=True, exist_ok=True)
        callbacks.append(
            ModelCheckpoint(
                dirpath=str(dirpath),
                monitor=checkpoint_cfg.get("monitor", "val/loss"),
                mode=checkpoint_cfg.get("mode", "min"),
                save_top_k=checkpoint_cfg.get("save_top_k", 1),
                save_last=checkpoint_cfg.get("save_last", False),
            )
        )
    callbacks.append(LearningRateMonitor(logging_interval="step"))

    trainer_cfg = dict(config.get("trainer", {}))
    trainer_cfg.update(
        {
            "logger": logger,
            "callbacks": callbacks,
            "fast_dev_run": fast_dev_run,
        }
    )

    trainer = pl.Trainer(**trainer_cfg)
    trainer.fit(model, datamodule=datamodule, ckpt_path=resume_from)

    if config.get("run_test", False):
        trainer.test(model=model, datamodule=datamodule, ckpt_path="best")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train SaShiMi on AudioSet.")
    parser.add_argument(
        "--config",
        type=Path,
        default=Path("src/configs/sashimi_audioset.yaml"),
        help="Path to the YAML config file.",
    )
    parser.add_argument(
        "--resume_from",
        type=str,
        default=None,
        help="Path to checkpoint for resuming.",
    )
    parser.add_argument(
        "--fast_dev_run",
        action="store_true",
        help="Run a single batch of train/val for debugging.",
    )
    args = parser.parse_args()
    main(args.config, args.resume_from, args.fast_dev_run)


