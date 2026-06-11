"""
Cálculo de índices de vigor a partir de canales RGB (y NIR opcional).
Todos los índices retornan np.ndarray float32 con valores en [-1, 1] o [0, 1].
"""

from __future__ import annotations

import numpy as np
import cv2


def _safe_divide(num: np.ndarray, den: np.ndarray, eps: float = 1e-6) -> np.ndarray:
    """División segura contra división por cero."""
    return np.where(np.abs(den) > eps, num / den, 0.0).astype(np.float32)


def normalize_rgb(rgb: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """
    Normaliza un frame BGR (uint8) y retorna canales R, G, B float32 en [0, 1].
    Acepta BGR (OpenCV) o RGB.
    """
    img = rgb.astype(np.float32) / 255.0
    if img.shape[2] == 3:
        # OpenCV es BGR
        b, g, r = img[:, :, 0], img[:, :, 1], img[:, :, 2]
    return r, g, b


# ─── Índices visibles (solo RGB) ──────────────────────────────────────────

def excess_green(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    ExG = 2G - R - B
    Rango aprox. [-1, 1]. Valores altos indican vegetación verde.
    """
    exg = 2.0 * g - r - b
    # Normalizar a [-1, 1]
    exg = np.clip(exg, -1.0, 1.0)
    return exg.astype(np.float32)


def vari(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    VARI = (G - R) / (G + R - B)
    Visible Atmospherically Resistant Index. Robusto a condiciones de luz.
    """
    num = g - r
    den = g + r - b
    return np.clip(_safe_divide(num, den), -1.0, 1.0)


def gli(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    GLI = (2G - R - B) / (2G + R + B)
    Green Leaf Index. Normalizado, rango [-1, 1].
    """
    num = 2.0 * g - r - b
    den = 2.0 * g + r + b
    return np.clip(_safe_divide(num, den), -1.0, 1.0)


def excess_red(r: np.ndarray, g: np.ndarray, b: np.ndarray) -> np.ndarray:
    """
    ExR = 1.4 * R - G  (útil para detectar hojas estresadas / rojizas)
    """
    return np.clip(1.4 * r - g, -1.0, 1.0).astype(np.float32)


def ngrdi(r: np.ndarray, g: np.ndarray) -> np.ndarray:
    """
    NGRDI = (G - R) / (G + R)
    Normalised Green-Red Difference Index.
    """
    return np.clip(_safe_divide(g - r, g + r), -1.0, 1.0)


# ─── Índices que requieren NIR ────────────────────────────────────────────

def ndvi(nir: np.ndarray, r: np.ndarray) -> np.ndarray:
    """
    NDVI = (NIR - R) / (NIR + R)
    Clásico. Requiere canal NIR real o estimado.
    """
    return np.clip(_safe_divide(nir - r, nir + r), -1.0, 1.0)


def savi(nir: np.ndarray, r: np.ndarray, L: float = 0.5) -> np.ndarray:
    """
    SAVI = (NIR - R) / (NIR + R + L) * (1 + L)
    Soil Adjusted Vegetation Index — mejor para plantas con suelo visible.
    """
    num = (nir - r) * (1.0 + L)
    den = nir + r + L
    return np.clip(_safe_divide(num, den), -1.0, 1.0)


# ─── Pipeline completo ────────────────────────────────────────────────────

def compute_all_indices(
    rgb_bgr: np.ndarray,
    nir: np.ndarray | None = None,
) -> dict[str, np.ndarray]:
    """
    Calcula todos los índices disponibles dado un frame BGR y NIR opcional.

    Args:
        rgb_bgr: Frame (H, W, 3) uint8 en formato BGR (OpenCV).
        nir:     Canal NIR (H, W) float32 en [0, 1]. Si es None, se omite NDVI/SAVI.

    Returns:
        Diccionario {nombre_índice: array float32 (H, W)}.
    """
    r, g, b = normalize_rgb(rgb_bgr)

    indices = {
        "ExG":   excess_green(r, g, b),
        "VARI":  vari(r, g, b),
        "GLI":   gli(r, g, b),
        "ExR":   excess_red(r, g, b),
        "NGRDI": ngrdi(r, g),
    }

    if nir is not None:
        indices["NDVI"] = ndvi(nir, r)
        indices["SAVI"] = savi(nir, r)

    return indices


def build_input_tensor(
    rgb_bgr: np.ndarray,
    depth: np.ndarray,
    nir_estimated: np.ndarray | None = None,
    indices: list[str] | None = None,
) -> np.ndarray:
    """
    Construye el tensor de entrada para el modelo.

    Args:
        rgb_bgr:        Frame (H, W, 3) uint8 BGR.
        depth:          Mapa de profundidad (H, W) float32 en mm.
        nir_estimated:  NIR estimado (H, W) float32 [0, 1].
        indices:        Lista de índices a incluir. Default: ["ExG", "VARI", "GLI"].

    Returns:
        Tensor (C, H, W) float32 normalizado.
    """
    if indices is None:
        indices = ["ExG", "VARI", "GLI"]

    h, w = rgb_bgr.shape[:2]
    channels = []

    # Canales RGB normalizados
    rgb_f = rgb_bgr.astype(np.float32) / 255.0
    channels.append(rgb_f[:, :, 2])  # R
    channels.append(rgb_f[:, :, 1])  # G
    channels.append(rgb_f[:, :, 0])  # B

    # Profundidad normalizada
    depth_norm = np.clip(depth / 3000.0, 0.0, 1.0).astype(np.float32)
    channels.append(depth_norm)

    # NIR estimado
    if nir_estimated is not None:
        channels.append(nir_estimated.astype(np.float32))

    # Índices de color
    all_indices = compute_all_indices(rgb_bgr, nir=nir_estimated)
    for idx_name in indices:
        if idx_name in all_indices:
            # Normalizar de [-1,1] a [0,1]
            ch = (all_indices[idx_name] + 1.0) / 2.0
            channels.append(ch)

    tensor = np.stack(channels, axis=0)  # (C, H, W)
    return tensor