"""
Visualización de mapas de vigor: overlays, heatmaps, paneles en tiempo real.
"""

from __future__ import annotations

import numpy as np
import cv2
import matplotlib.pyplot as plt
import matplotlib.colors as mcolors
from typing import Optional


# Colormap personalizado: rojo (estrés) → amarillo → verde (vigoroso)
VIGOR_CMAP = plt.cm.RdYlGn


def vigor_to_color(
    vigor_map: np.ndarray,
    colormap: str = "RdYlGn",
    vmin: float = 0.0,
    vmax: float = 1.0,
) -> np.ndarray:
    """
    Convierte mapa de vigor float32 [0,1] a imagen BGR uint8 con colormap.

    Returns:
        (H, W, 3) uint8 BGR
    """
    cmap = plt.get_cmap(colormap)
    normalized = np.clip((vigor_map - vmin) / (vmax - vmin + 1e-6), 0, 1)
    rgba = cmap(normalized)                            # (H, W, 4) float
    rgb = (rgba[:, :, :3] * 255).astype(np.uint8)     # (H, W, 3) RGB
    return cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)        # → BGR


def create_overlay(
    rgb_bgr: np.ndarray,
    vigor_map: np.ndarray,
    plant_mask: Optional[np.ndarray] = None,
    alpha: float = 0.6,
    colormap: str = "RdYlGn",
) -> np.ndarray:
    """
    Superpone el heatmap de vigor sobre la imagen RGB.

    Args:
        rgb_bgr:    Imagen original (H, W, 3) uint8
        vigor_map:  Mapa de vigor (H, W) float32 [0, 1]
        plant_mask: Máscara de planta (H, W) uint8. Fuera de la máscara = original.
        alpha:      Opacidad del overlay (0 = solo RGB, 1 = solo heatmap)

    Returns:
        overlay (H, W, 3) uint8
    """
    heatmap_bgr = vigor_to_color(vigor_map, colormap=colormap)

    if plant_mask is not None:
        mask_bool = plant_mask > 0
        result = rgb_bgr.copy()
        blended = cv2.addWeighted(rgb_bgr, 1 - alpha, heatmap_bgr, alpha, 0)
        result[mask_bool] = blended[mask_bool]
    else:
        result = cv2.addWeighted(rgb_bgr, 1 - alpha, heatmap_bgr, alpha, 0)

    return result


def draw_score_badge(
    image: np.ndarray,
    score: float,
    position: tuple[int, int] = (10, 10),
    font_scale: float = 1.2,
) -> np.ndarray:
    """Dibuja el score de vigor como badge sobre la imagen."""
    img = image.copy()

    # Color del badge según score
    if score >= 70:
        bg_color = (30, 160, 30)    # Verde
    elif score >= 40:
        bg_color = (20, 170, 220)   # Amarillo
    else:
        bg_color = (30, 30, 200)    # Rojo

    text = f"Vigor: {score:.1f}"
    x, y = position

    # Fondo del badge
    (tw, th), baseline = cv2.getTextSize(text, cv2.FONT_HERSHEY_SIMPLEX, font_scale, 2)
    cv2.rectangle(img, (x - 5, y - 5), (x + tw + 5, y + th + baseline + 5), bg_color, -1)
    cv2.putText(img, text, (x, y + th), cv2.FONT_HERSHEY_SIMPLEX, font_scale, (255, 255, 255), 2)

    return img


def draw_fps(image: np.ndarray, fps: float) -> np.ndarray:
    img = image.copy()
    text = f"FPS: {fps:.1f}"
    cv2.putText(img, text, (10, image.shape[0] - 15),
                cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    return img


def create_side_panel(
    rgb_bgr: np.ndarray,
    overlay: np.ndarray,
    vigor_map: np.ndarray,
    score: float,
    depth: Optional[np.ndarray] = None,
) -> np.ndarray:
    """
    Panel completo con: RGB original | Overlay | Histograma de vigor.

    Returns:
        Panel concatenado horizontalmente (H, 3*W o 2*W, 3) uint8
    """
    h, w = rgb_bgr.shape[:2]

    # Heatmap puro
    heatmap = vigor_to_color(vigor_map)

    # Leyenda del colormap
    legend = _make_colorbar(h, width=40)

    # Concatenar: RGB | Overlay | Heatmap puro | Leyenda
    panel = np.concatenate([rgb_bgr, overlay, heatmap, legend], axis=1)

    # Añadir score
    panel = draw_score_badge(panel, score)

    return panel


def _make_colorbar(height: int, width: int = 40) -> np.ndarray:
    """Barra de color vertical de 0 (rojo) a 1 (verde)."""
    gradient = np.linspace(1, 0, height).reshape(height, 1)
    gradient = np.tile(gradient, (1, width)).astype(np.float32)
    return vigor_to_color(gradient)


def save_result(
    output_path: str,
    rgb_bgr: np.ndarray,
    vigor_map: np.ndarray,
    plant_mask: Optional[np.ndarray],
    score: float,
):
    """Guarda la visualización completa en disco."""
    overlay = create_overlay(rgb_bgr, vigor_map, plant_mask)
    panel = create_side_panel(rgb_bgr, overlay, vigor_map, score)
    cv2.imwrite(output_path, panel)
    return panel