#!/usr/bin/env python3
"""
Entrenamiento del modelo de vigor vegetal.

Correr:
    python scripts/train.py --config configs/train.yaml
    python scripts/train.py --config configs/train.yaml --resume checkpoints/last.ckpt
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import yaml
import torch
import lightning as L
from lightning.pytorch.callbacks import (
    ModelCheckpoint,
    EarlyStopping,
    LearningRateMonitor,
    RichProgressBar,
)
from lightning.pytorch.loggers import TensorBoardLogger
from loguru import logger

from src.training.trainer import PlantVigorModule
from src.training.dataset import PlantVigorDataModule


@click.command()
@click.option("--config", "-c", default="configs/train.yaml", help="Ruta al config YAML")
@click.option("--resume", "-r", default=None, help="Checkpoint para continuar entrenamiento")
@click.option("--fast-dev", is_flag=True, help="Correr solo 2 batches (debug)")
def train(config: str, resume: str | None, fast_dev: bool):
    """Entrena el modelo de vigor vegetal."""

    # Cargar configuración
    with open(config) as f:
        cfg = yaml.safe_load(f)

    # Semilla
    L.seed_everything(cfg["training"]["seed"], workers=True)

    logger.info(f"Configuración: {config}")
    logger.info(f"Dispositivo: {cfg['inference']['device']}")

    # Módulos
    datamodule = PlantVigorDataModule(cfg)
    model = PlantVigorModule(cfg)

    # Callbacks
    checkpoint_dir = Path(cfg["paths"]["checkpoints"])
    checkpoint_dir.mkdir(parents=True, exist_ok=True)

    callbacks = [
        ModelCheckpoint(
            dirpath=str(checkpoint_dir),
            filename="epoch{epoch:03d}-val_loss{val/loss:.4f}",
            monitor="val/loss",
            mode="min",
            save_top_k=3,
            save_last=True,
            auto_insert_metric_name=False,
        ),
        EarlyStopping(
            monitor="val/loss",
            patience=cfg["training"]["early_stopping_patience"],
            mode="min",
            verbose=True,
        ),
        LearningRateMonitor(logging_interval="epoch"),
        RichProgressBar(),
    ]

    # Logger
    tb_logger = TensorBoardLogger(
        save_dir=cfg["paths"]["logs"],
        name="plant-vigor",
    )

    # Trainer
    trainer = L.Trainer(
        max_epochs=cfg["training"]["epochs"],
        accelerator="auto",
        devices="auto",
        precision="16-mixed" if cfg["inference"].get("half_precision", False) else "32",
        callbacks=callbacks,
        logger=tb_logger,
        fast_dev_run=fast_dev,
        log_every_n_steps=10,
        deterministic=True,
    )

    # Entrenar
    trainer.fit(model, datamodule=datamodule, ckpt_path=resume)
    logger.info(f"Entrenamiento completado. Mejor checkpoint: {callbacks[0].best_model_path}")


if __name__ == "__main__":
    train()