"""
Pipeline completo de inferencia: frame RGBD → mapa de vigor + score.
Soporta PyTorch (.pt) y ONNX Runtime para despliegue.
"""

from __future__ import annotations

import time
import numpy as np
import cv2
import torch

from loguru import logger
from pathlib import Path

from src.capture.realsense_capture import RGBDFrame
from src.preprocessing.color_indices import build_input_tensor
from src.preprocessing.segmentation import get_plant_mask


class VigorInferencePipeline:
    """
    Pipeline end-to-end para inferencia de vigor en tiempo real.

    Uso:
        pipeline = VigorInferencePipeline.from_config(config)
        result = pipeline.process(frame)
        vigor_map, score = result["vigor_map"], result["score"]
    """

    def __init__(
        self,
        model,
        device: str = "cpu",
        half_precision: bool = False,
        smooth_temporal: bool = True,
        smooth_alpha: float = 0.7,
        input_size: tuple[int, int] = (256, 256),
        indices: list[str] | None = None,
        segmentation_config: dict | None = None,
    ):
        self.device = torch.device(device)
        self.half = half_precision and (device != "cpu")
        self.smooth_temporal = smooth_temporal
        self.smooth_alpha = smooth_alpha
        self.input_size = input_size
        self.indices = indices or ["ExG", "VARI", "GLI"]
        self.seg_config = segmentation_config or {}

        self.model = model.to(self.device).eval()
        if self.half:
            self.model = self.model.half()

        self._prev_vigor: np.ndarray | None = None
        self._frame_times: list[float] = []

    @classmethod
    def from_checkpoint(cls, checkpoint_path: str, config: dict) -> "VigorInferencePipeline":
        """Carga modelo desde checkpoint .pt de Lightning."""
        from src.training.trainer import PlantVigorModule

        module = PlantVigorModule.load_from_checkpoint(checkpoint_path, config=config)
        return cls(
            model=module.model,
            device=config["inference"]["device"],
            half_precision=config["inference"].get("half_precision", False),
            smooth_temporal=config["inference"].get("smooth_temporal", True),
            smooth_alpha=config["inference"].get("smooth_alpha", 0.7),
            indices=config["features"].get("indices", ["ExG", "VARI", "GLI"]),
            segmentation_config=config["preprocessing"].get("segmentation", {}),
        )

    @classmethod
    def from_config(cls, config: dict) -> "VigorInferencePipeline":
        """Factory desde configuración YAML."""
        ckpt = config["model"].get("checkpoint")
        if ckpt:
            return cls.from_checkpoint(ckpt, config)
        else:
            from src.models.unet import build_model
            model = build_model(config["model"])
            logger.warning("Usando modelo sin pesos entrenados (solo para prueba de pipeline)")
            return cls(
                model=model,
                device=config["inference"]["device"],
                indices=config["features"].get("indices", ["ExG", "VARI", "GLI"]),
                segmentation_config=config["preprocessing"].get("segmentation", {}),
            )

    @torch.no_grad()
    def process(self, frame: RGBDFrame) -> dict:
        """
        Procesa un frame RGBD y retorna mapa de vigor y score.

        Returns:
            {
                "vigor_map":  np.ndarray (H, W) float32 en [0, 1]
                "score":      float en [0, 100]
                "plant_mask": np.ndarray (H, W) uint8
                "latency_ms": float
            }
        """
        t0 = time.perf_counter()

        # 1. Segmentación de planta
        plant_mask = get_plant_mask(
            frame.rgb,
            frame.depth,
            method=self.seg_config.get("method", "threshold"),
            config=self.seg_config,
        )

        # 2. Construir tensor de entrada
        tensor = build_input_tensor(frame.rgb, frame.depth, indices=self.indices)  # (C, H, W)
        orig_h, orig_w = tensor.shape[1], tensor.shape[2]

        # 3. Redimensionar al tamaño de entrada del modelo
        tensor_resized = np.stack([
            cv2.resize(tensor[c], self.input_size[::-1], interpolation=cv2.INTER_LINEAR)
            for c in range(tensor.shape[0])
        ], axis=0)

        # 4. Inferencia
        x = torch.from_numpy(tensor_resized).unsqueeze(0)  # (1, C, H, W)
        x = x.to(self.device)
        if self.half:
            x = x.half()

        vigor_pred = self.model(x)  # (1, 1, H, W)
        vigor_map = vigor_pred.squeeze().float().cpu().numpy()  # (H, W)

        # 5. Restaurar resolución original
        vigor_map = cv2.resize(vigor_map, (orig_w, orig_h), interpolation=cv2.INTER_LINEAR)

        # 6. Suavizado temporal (EMA)
        if self.smooth_temporal and self._prev_vigor is not None:
            vigor_map = self.smooth_alpha * self._prev_vigor + (1 - self.smooth_alpha) * vigor_map
        self._prev_vigor = vigor_map.copy()

        # 7. Score global (solo píxeles de planta)
        plant_pixels = vigor_map[plant_mask > 0]
        score = float(plant_pixels.mean() * 100) if len(plant_pixels) > 0 else 0.0

        latency_ms = (time.perf_counter() - t0) * 1000
        self._frame_times.append(latency_ms)

        return {
            "vigor_map":  vigor_map.astype(np.float32),
            "score":      score,
            "plant_mask": plant_mask,
            "latency_ms": latency_ms,
        }

    @property
    def avg_fps(self) -> float:
        if not self._frame_times:
            return 0.0
        recent = self._frame_times[-30:]
        return 1000.0 / (sum(recent) / len(recent))

    def reset_temporal(self):
        """Reinicia el buffer de suavizado temporal."""
        self._prev_vigor = None