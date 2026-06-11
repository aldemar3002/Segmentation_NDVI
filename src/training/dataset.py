"""
Dataset y DataModule para entrenamiento del modelo de vigor vegetal.
Espera pares: imagen RGBD (tensor .npy) + mapa de vigor ground truth (.npy).
"""

from __future__ import annotations

import numpy as np
from pathlib import Path
from typing import Optional

import torch
from torch.utils.data import Dataset, DataLoader, random_split
import lightning as L
import albumentations as A
from albumentations.pytorch import ToTensorV2
from loguru import logger


class PlantVigorDataset(Dataset):
    """
    Dataset de pares (tensor_entrada, vigor_gt).

    Estructura esperada del directorio:
        data/processed/
            sample_0001_input.npy    # (C, H, W) float32
            sample_0001_vigor.npy    # (1, H, W) float32 en [0, 1]
            sample_0002_input.npy
            ...
    """

    def __init__(
        self,
        data_dir: str | Path,
        transform: Optional[A.Compose] = None,
        input_suffix: str = "_input.npy",
        target_suffix: str = "_vigor.npy",
    ):
        self.data_dir = Path(data_dir)
        self.transform = transform

        self.samples = sorted(self.data_dir.glob(f"*{input_suffix}"))
        self.input_suffix = input_suffix
        self.target_suffix = target_suffix

        if len(self.samples) == 0:
            logger.warning(f"No se encontraron muestras en {self.data_dir}")
        else:
            logger.info(f"Dataset: {len(self.samples)} muestras en {self.data_dir}")

    def __len__(self) -> int:
        return len(self.samples)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        input_path = self.samples[idx]
        target_path = self.data_dir / input_path.name.replace(
            self.input_suffix, self.target_suffix
        )

        # Cargar arrays
        x = np.load(str(input_path)).astype(np.float32)   # (C, H, W)
        y = np.load(str(target_path)).astype(np.float32)  # (1, H, W) o (H, W)

        if y.ndim == 2:
            y = y[np.newaxis, ...]  # (1, H, W)

        # Albumentations espera HWC
        if self.transform:
            # Transponer a HWC para augmentación
            x_hwc = x.transpose(1, 2, 0)
            y_hw = y.squeeze(0)
            result = self.transform(image=x_hwc, mask=y_hw)
            x = result["image"]   # ya es tensor CHW por ToTensorV2
            y = result["mask"].unsqueeze(0)
        else:
            x = torch.from_numpy(x)
            y = torch.from_numpy(y)

        return x, y


def get_train_transforms(config: dict) -> A.Compose:
    aug = config.get("augmentation", {})
    transforms = []

    if aug.get("random_crop", {}).get("enabled", True):
        h = aug["random_crop"].get("height", 256)
        w = aug["random_crop"].get("width", 256)
        transforms.append(A.RandomCrop(height=h, width=w))

    if aug.get("horizontal_flip", True):
        transforms.append(A.HorizontalFlip(p=0.5))

    if aug.get("vertical_flip", False):
        transforms.append(A.VerticalFlip(p=0.5))

    rot = aug.get("rotation_limit", 20)
    if rot > 0:
        transforms.append(A.Rotate(limit=rot, p=0.4))

    brightness = aug.get("brightness_limit", 0.3)
    contrast = aug.get("contrast_limit", 0.3)
    if brightness > 0 or contrast > 0:
        transforms.append(
            A.RandomBrightnessContrast(
                brightness_limit=brightness,
                contrast_limit=contrast,
                p=0.5
            )
        )

    transforms.append(ToTensorV2())
    return A.Compose(transforms)


def get_val_transforms(config: dict) -> A.Compose:
    transforms = []
    crop_cfg = config.get("augmentation", {}).get("random_crop", {})
    if crop_cfg.get("enabled", True):
        h = crop_cfg.get("height", 256)
        w = crop_cfg.get("width", 256)
        transforms.append(A.CenterCrop(height=h, width=w))
    transforms.append(ToTensorV2())
    return A.Compose(transforms)


class PlantVigorDataModule(L.LightningDataModule):
    """
    DataModule de Lightning para gestionar train/val/test splits.
    """

    def __init__(self, config: dict):
        super().__init__()
        self.config = config
        self.data_dir = Path(config["paths"]["data_processed"])
        self.batch_size = config["training"]["batch_size"]
        self.val_split = config["training"].get("val_split", 0.15)
        self.num_workers = config.get("num_workers", 4)

    def setup(self, stage: str | None = None):
        full_dataset = PlantVigorDataset(
            self.data_dir,
            transform=get_train_transforms(self.config),
        )

        n_val = int(len(full_dataset) * self.val_split)
        n_train = len(full_dataset) - n_val

        self.train_ds, self.val_ds = random_split(
            full_dataset,
            [n_train, n_val],
            generator=torch.Generator().manual_seed(self.config["training"]["seed"]),
        )

        # Aplicar transforms de val al split de validación
        self.val_ds.dataset = PlantVigorDataset(
            self.data_dir,
            transform=get_val_transforms(self.config),
        )

        logger.info(f"Split: {n_train} train / {n_val} val")

    def train_dataloader(self) -> DataLoader:
        return DataLoader(
            self.train_ds,
            batch_size=self.batch_size,
            shuffle=True,
            num_workers=self.num_workers,
            pin_memory=True,
            drop_last=True,
        )

    def val_dataloader(self) -> DataLoader:
        return DataLoader(
            self.val_ds,
            batch_size=self.batch_size,
            shuffle=False,
            num_workers=self.num_workers,
            pin_memory=True,
        )