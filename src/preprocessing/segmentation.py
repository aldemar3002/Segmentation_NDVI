"""
Segmentación de planta vs fondo en imágenes RGBD.
Métodos: umbral por índice de color, GrabCut, watershed.
"""

from __future__ import annotations

import numpy as np
import cv2
from loguru import logger

from .color_indices import excess_green, normalize_rgb


def segment_by_color_index(
    rgb_bgr: np.ndarray,
    index: str = "ExG",
    threshold: float = 0.05,
    kernel_size: int = 5,
) -> np.ndarray:
    """
    Máscara binaria simple basada en umbral del índice de color.

    Returns:
        mask (H, W) uint8: 255 = planta, 0 = fondo.
    """
    r, g, b = normalize_rgb(rgb_bgr)

    if index == "ExG":
        idx_map = excess_green(r, g, b)
    elif index == "VARI":
        from .color_indices import vari
        idx_map = vari(r, g, b)
    elif index == "GLI":
        from .color_indices import gli
        idx_map = gli(r, g, b)
    else:
        raise ValueError(f"Índice desconocido: {index}")

    mask = (idx_map > threshold).astype(np.uint8) * 255

    # Morfología para limpiar ruido
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (kernel_size, kernel_size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, kernel)
    mask = cv2.morphologyEx(mask, cv2.MORPH_CLOSE, kernel)

    return mask


def segment_by_depth(
    depth: np.ndarray,
    min_mm: float = 100.0,
    max_mm: float = 1500.0,
) -> np.ndarray:
    """
    Máscara basada en rango de profundidad.
    Útil cuando la planta está a distancia conocida.
    """
    mask = np.logical_and(depth >= min_mm, depth <= max_mm)
    return (mask * 255).astype(np.uint8)


def segment_grabcut(
    rgb_bgr: np.ndarray,
    iterations: int = 5,
    margin_ratio: float = 0.1,
) -> np.ndarray:
    """
    Segmentación con GrabCut usando rect central como ROI inicial.
    Más preciso que umbral pero más lento (~200ms en CPU).
    """
    h, w = rgb_bgr.shape[:2]
    margin_x = int(w * margin_ratio)
    margin_y = int(h * margin_ratio)
    rect = (margin_x, margin_y, w - 2 * margin_x, h - 2 * margin_y)

    mask_gc = np.zeros((h, w), np.uint8)
    bgd_model = np.zeros((1, 65), np.float64)
    fgd_model = np.zeros((1, 65), np.float64)

    cv2.grabCut(rgb_bgr, mask_gc, rect, bgd_model, fgd_model, iterations, cv2.GC_INIT_WITH_RECT)

    # 0 y 2 = fondo definido/probable, 1 y 3 = planta
    mask_out = np.where((mask_gc == 2) | (mask_gc == 0), 0, 255).astype(np.uint8)
    return mask_out


def combine_masks(
    color_mask: np.ndarray,
    depth_mask: np.ndarray | None = None,
    operation: str = "and",
) -> np.ndarray:
    """
    Combina máscara de color y de profundidad.

    Args:
        operation: "and" (intersección) | "or" (unión).
    """
    if depth_mask is None:
        return color_mask

    if operation == "and":
        return cv2.bitwise_and(color_mask, depth_mask)
    elif operation == "or":
        return cv2.bitwise_or(color_mask, depth_mask)
    else:
        raise ValueError(f"Operación desconocida: {operation}")


def get_plant_mask(
    rgb_bgr: np.ndarray,
    depth: np.ndarray | None = None,
    method: str = "threshold",
    config: dict | None = None,
) -> np.ndarray:
    """
    Punto de entrada principal para segmentación.

    Args:
        method: "threshold" | "grabcut" | "depth" | "combined"

    Returns:
        mask (H, W) uint8: 255 planta, 0 fondo.
    """
    cfg = config or {}

    if method == "threshold":
        return segment_by_color_index(
            rgb_bgr,
            index=cfg.get("threshold_channel", "ExG"),
            threshold=cfg.get("threshold_value", 0.05),
        )
    elif method == "grabcut":
        return segment_grabcut(rgb_bgr)
    elif method == "depth":
        if depth is None:
            raise ValueError("depth es necesario para método 'depth'")
        return segment_by_depth(depth)
    elif method == "combined":
        color_mask = segment_by_color_index(rgb_bgr)
        depth_mask = segment_by_depth(depth) if depth is not None else None
        return combine_masks(color_mask, depth_mask, operation="and")
    else:
        raise ValueError(f"Método de segmentación desconocido: {method}")