"""
LightningModule para entrenamiento del modelo de vigor vegetal.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F
import lightning as L
from loguru import logger

from src.models.unet import PlantVigorUNet, build_model


class CombinedLoss(nn.Module):
    """MSE + penalización de gradiente espacial para mapas suaves."""

    def __init__(self, mse_weight: float = 0.8, grad_weight: float = 0.2):
        super().__init__()
        self.mse_weight = mse_weight
        self.grad_weight = grad_weight

    def gradient_loss(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        """Penaliza diferencias en gradientes espaciales."""
        pred_dx = pred[:, :, :, 1:] - pred[:, :, :, :-1]
        pred_dy = pred[:, :, 1:, :] - pred[:, :, :-1, :]
        tgt_dx = target[:, :, :, 1:] - target[:, :, :, :-1]
        tgt_dy = target[:, :, 1:, :] - target[:, :, :-1, :]
        return F.l1_loss(pred_dx, tgt_dx) + F.l1_loss(pred_dy, tgt_dy)

    def forward(self, pred: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
        mse = F.mse_loss(pred, target)
        grad = self.gradient_loss(pred, target)
        return self.mse_weight * mse + self.grad_weight * grad


def get_loss_fn(loss_name: str) -> nn.Module:
    if loss_name == "mse":
        return nn.MSELoss()
    elif loss_name == "mae":
        return nn.L1Loss()
    elif loss_name == "huber":
        return nn.HuberLoss(delta=0.1)
    elif loss_name == "combined":
        return CombinedLoss()
    else:
        raise ValueError(f"Loss desconocida: {loss_name}")


class PlantVigorModule(L.LightningModule):
    """
    Módulo de entrenamiento. Gestiona forward, loss, métricas, optimizador.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.save_hyperparameters()
        self.config = config

        self.model = build_model(config["model"])
        self.loss_fn = get_loss_fn(config["training"].get("loss", "mse"))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.model(x)

    def _shared_step(self, batch, stage: str) -> torch.Tensor:
        x, y = batch
        y_hat = self(x)

        # Asegurar mismo tamaño
        if y_hat.shape != y.shape:
            y_hat = F.interpolate(y_hat, size=y.shape[-2:], mode="bilinear", align_corners=True)

        loss = self.loss_fn(y_hat, y)

        # Métricas adicionales
        with torch.no_grad():
            mae = F.l1_loss(y_hat, y)
            rmse = torch.sqrt(F.mse_loss(y_hat, y))

        self.log(f"{stage}/loss", loss, on_epoch=True, prog_bar=True)
        self.log(f"{stage}/mae",  mae,  on_epoch=True)
        self.log(f"{stage}/rmse", rmse, on_epoch=True)

        return loss

    def training_step(self, batch, batch_idx):
        return self._shared_step(batch, "train")

    def validation_step(self, batch, batch_idx):
        return self._shared_step(batch, "val")

    def configure_optimizers(self):
        lr = self.config["training"]["learning_rate"]
        wd = self.config["training"].get("weight_decay", 1e-5)

        optimizer = torch.optim.AdamW(self.parameters(), lr=lr, weight_decay=wd)

        scheduler_name = self.config["training"].get("scheduler", "cosine")
        epochs = self.config["training"]["epochs"]

        if scheduler_name == "cosine":
            scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)
        elif scheduler_name == "step":
            scheduler = torch.optim.lr_scheduler.StepLR(optimizer, step_size=epochs // 3, gamma=0.3)
        elif scheduler_name == "plateau":
            scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, patience=10, factor=0.5)
            return {"optimizer": optimizer, "lr_scheduler": {"scheduler": scheduler, "monitor": "val/loss"}}
        else:
            return optimizer

        return [optimizer], [scheduler]