"""
test_model.py --- IGNORE ---
    --- IGNORE ---
Pruebas unitarias para el modelo de vigor vegetal en src.models.unet.
Verifica que el modelo procese tensores de entrada con diferentes canales y produzca salidas con formas 
y rangos correctos.
"""

import torch
import pytest
from src.models.unet import PlantVigorUNet, VigorScoreHead


def test_unet_forward_simple():
    """Forward pass con encoder simple (sin timm)."""
    model = PlantVigorUNet(in_channels=8, out_channels=1, encoder_name=None)
    x = torch.randn(2, 8, 256, 256)
    y = model(x)
    assert y.shape == (2, 1, 256, 256)
    assert y.min() >= 0.0, "Sigmoid debería mantener valores >= 0"
    assert y.max() <= 1.0, "Sigmoid debería mantener valores <= 1"


def test_unet_different_input_channels():
    """El modelo acepta distinto número de canales de entrada."""
    for in_ch in [4, 6, 8, 10]:
        model = PlantVigorUNet(in_channels=in_ch, out_channels=1, encoder_name=None)
        x = torch.randn(1, in_ch, 128, 128)
        y = model(x)
        assert y.shape == (1, 1, 128, 128), f"Fallo con in_channels={in_ch}"


def test_vigor_score_head():
    """VigorScoreHead computa un score en [0, 100]."""
    head = VigorScoreHead()
    vigor_map = torch.rand(4, 1, 256, 256)  # B=4
    scores = head(vigor_map)
    assert scores.shape == (4,)
    assert (scores >= 0).all()
    assert (scores <= 100).all()


def test_vigor_score_with_mask():
    """VigorScoreHead respeta la máscara de planta."""
    head = VigorScoreHead()
    vigor_map = torch.ones(1, 1, 64, 64) * 0.8
    mask = torch.zeros(1, 1, 64, 64)
    mask[:, :, 10:20, 10:20] = 1.0
    score = head(vigor_map, mask)
    assert abs(score.item() - 80.0) < 1.0