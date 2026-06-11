"""
test_color_indices.py --- IGNORE ---
    --- IGNORE ---  
Pruebas unitarias para funciones de índices de color en src.preprocessing.color_indices.
Verifica que los índices se calculen correctamente y estén en los rangos esperados.
"""

import numpy as np
import pytest
from src.preprocessing.color_indices import (
    excess_green, vari, gli, ndvi,
    compute_all_indices, build_input_tensor,
)


def make_bgr(r_val, g_val, b_val, h=64, w=64):
    img = np.zeros((h, w, 3), dtype=np.uint8)
    img[:, :, 0] = b_val
    img[:, :, 1] = g_val
    img[:, :, 2] = r_val
    return img


def test_exg_pure_green():
    """Imagen verde pura debe dar ExG > 0."""
    bgr = make_bgr(0, 255, 0)
    r, g, b = bgr[:,:,2]/255, bgr[:,:,1]/255, bgr[:,:,0]/255
    result = excess_green(r, g, b)
    assert result.mean() > 0, "ExG debería ser positivo para verde puro"


def test_exg_pure_red():
    """Imagen roja debe dar ExG < 0."""
    bgr = make_bgr(255, 0, 0)
    r, g, b = bgr[:,:,2]/255, bgr[:,:,1]/255, bgr[:,:,0]/255
    result = excess_green(r, g, b)
    assert result.mean() < 0, "ExG debería ser negativo para rojo puro"


def test_vari_range():
    """VARI debe estar en [-1, 1]."""
    bgr = np.random.randint(0, 255, (128, 128, 3), dtype=np.uint8)
    r, g, b = bgr[:,:,2]/255, bgr[:,:,1]/255, bgr[:,:,0]/255
    result = vari(r, g, b)
    assert result.min() >= -1.0 - 1e-5
    assert result.max() <= 1.0 + 1e-5


def test_ndvi_same_bands():
    """NDVI con NIR == R debería ser ~0."""
    band = np.ones((64, 64), dtype=np.float32) * 0.5
    result = ndvi(band, band)
    np.testing.assert_allclose(result, 0.0, atol=1e-5)


def test_compute_all_indices_keys():
    bgr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    indices = compute_all_indices(bgr)
    for key in ["ExG", "VARI", "GLI", "ExR", "NGRDI"]:
        assert key in indices, f"Falta índice: {key}"


def test_build_input_tensor_shape():
    bgr = np.random.randint(0, 255, (480, 640, 3), dtype=np.uint8)
    depth = np.random.uniform(500, 2000, (480, 640)).astype(np.float32)
    tensor = build_input_tensor(bgr, depth)
    # R, G, B, D, ExG, VARI, GLI = 7 canales
    assert tensor.ndim == 3
    assert tensor.shape[0] == 7
    assert tensor.shape[1] == 480
    assert tensor.shape[2] == 640


def test_build_input_tensor_range():
    bgr = np.random.randint(0, 255, (64, 64, 3), dtype=np.uint8)
    depth = np.random.uniform(0, 3000, (64, 64)).astype(np.float32)
    tensor = build_input_tensor(bgr, depth)
    assert tensor.min() >= 0.0 - 1e-5
    assert tensor.max() <= 1.0 + 1e-5