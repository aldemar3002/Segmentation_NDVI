"""
U-Net con encoder pre-entrenado (timm) adaptado para tensores multi-canal.
Soporta 4–10 canales de entrada (RGB + depth + índices + NIR estimado).
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F

try:
    import timm
    TIMM_AVAILABLE = True
except ImportError:
    TIMM_AVAILABLE = False


# ─── Bloques base ─────────────────────────────────────────────────────────

class ConvBNReLU(nn.Sequential):
    def __init__(self, in_ch: int, out_ch: int, kernel: int = 3, dilation: int = 1):
        pad = dilation
        super().__init__(
            nn.Conv2d(in_ch, out_ch, kernel, padding=pad, dilation=dilation, bias=False),
            nn.BatchNorm2d(out_ch),
            nn.ReLU(inplace=True),
        )


class DoubleConv(nn.Module):
    def __init__(self, in_ch: int, out_ch: int):
        super().__init__()
        self.block = nn.Sequential(
            ConvBNReLU(in_ch, out_ch),
            ConvBNReLU(out_ch, out_ch),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.block(x)


class UpBlock(nn.Module):
    """Decoder block: upsample bilinear + concatenación + DoubleConv."""

    def __init__(self, in_ch: int, skip_ch: int, out_ch: int):
        super().__init__()
        self.up = nn.Upsample(scale_factor=2, mode="bilinear", align_corners=True)
        self.conv = DoubleConv(in_ch + skip_ch, out_ch)

    def forward(self, x: torch.Tensor, skip: torch.Tensor) -> torch.Tensor:
        x = self.up(x)
        # Recortar skip si hay desajuste de tamaño
        if x.shape != skip.shape:
            skip = skip[:, :, : x.shape[2], : x.shape[3]]
        x = torch.cat([x, skip], dim=1)
        return self.conv(x)


# ─── Encoder simple (sin timm) ────────────────────────────────────────────

class SimpleEncoder(nn.Module):
    """Encoder básico para usar sin timm o con <4 canales."""

    def __init__(self, in_channels: int):
        super().__init__()
        self.enc1 = DoubleConv(in_channels, 64)
        self.enc2 = DoubleConv(64, 128)
        self.enc3 = DoubleConv(128, 256)
        self.enc4 = DoubleConv(256, 512)
        self.pool = nn.MaxPool2d(2)
        self.out_channels = [64, 128, 256, 512]

    def forward(self, x: torch.Tensor) -> list[torch.Tensor]:
        s1 = self.enc1(x)
        s2 = self.enc2(self.pool(s1))
        s3 = self.enc3(self.pool(s2))
        s4 = self.enc4(self.pool(s3))
        return [s1, s2, s3, s4]


# ─── U-Net principal ──────────────────────────────────────────────────────

class PlantVigorUNet(nn.Module):
    """
    U-Net para predicción de mapa de vigor vegetal (regresión).

    Args:
        in_channels:    Número de canales de entrada (RGB + depth + indices...).
        out_channels:   1 para mapa de vigor continuo, N para clasificación.
        encoder_name:   Backbone timm (ej. "resnet34"). None = encoder simple.
        pretrained:     Cargar pesos ImageNet en el encoder.

    Shapes:
        Input:  (B, in_channels, H, W)
        Output: (B, out_channels, H, W), valores en [0, 1] tras sigmoid.
    """

    def __init__(
        self,
        in_channels: int = 8,
        out_channels: int = 1,
        encoder_name: str | None = "resnet34",
        pretrained: bool = True,
    ):
        super().__init__()

        self.in_channels = in_channels
        self.out_channels = out_channels

        # ── Encoder ──
        if encoder_name and TIMM_AVAILABLE:
            # Crear encoder timm con 3 canales y adaptar primer layer
            self.encoder = timm.create_model(
                encoder_name,
                pretrained=pretrained,
                features_only=True,
                out_indices=(0, 1, 2, 3),
            )
            enc_channels = self.encoder.feature_info.channels()

            # Adaptar primer conv para in_channels != 3
            if in_channels != 3:
                first_conv = self._get_first_conv(self.encoder)
                new_conv = nn.Conv2d(
                    in_channels,
                    first_conv.out_channels,
                    kernel_size=first_conv.kernel_size,
                    stride=first_conv.stride,
                    padding=first_conv.padding,
                    bias=False,
                )
                # Copiar pesos RGB y promediar para canales extra
                with torch.no_grad():
                    new_conv.weight[:, :3] = first_conv.weight
                    if in_channels > 3:
                        mean_w = first_conv.weight.mean(dim=1, keepdim=True)
                        for i in range(3, in_channels):
                            new_conv.weight[:, i:i+1] = mean_w
                self._set_first_conv(self.encoder, encoder_name, new_conv)

            bottleneck_ch = enc_channels[-1]
        else:
            self.encoder = SimpleEncoder(in_channels)
            enc_channels = self.encoder.out_channels
            bottleneck_ch = enc_channels[-1]

        # ── Bottleneck ──
        self.bottleneck = DoubleConv(bottleneck_ch, bottleneck_ch * 2)
        bot_ch = bottleneck_ch * 2

        # ── Decoder (4 upsampling) ──
        self.up4 = UpBlock(bot_ch,       enc_channels[3], 512)
        self.up3 = UpBlock(512,          enc_channels[2], 256)
        self.up2 = UpBlock(256,          enc_channels[1], 128)
        self.up1 = UpBlock(128,          enc_channels[0], 64)

        # ── Cabeza de salida ──
        self.head = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size=3, padding=1),
            nn.ReLU(inplace=True),
            nn.Conv2d(32, out_channels, kernel_size=1),
            nn.Sigmoid(),  # vigor en [0, 1]
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        if hasattr(self.encoder, 'forward') and isinstance(self.encoder, SimpleEncoder):
            skips = self.encoder(x)
        else:
            skips = self.encoder(x)

        bot = self.bottleneck(skips[-1])
        d = self.up4(bot,     skips[3])
        d = self.up3(d,       skips[2])
        d = self.up2(d,       skips[1])
        d = self.up1(d,       skips[0])
        return self.head(d)

    @staticmethod
    def _get_first_conv(encoder) -> nn.Conv2d:
        for module in encoder.modules():
            if isinstance(module, nn.Conv2d):
                return module
        raise RuntimeError("No se encontró primera Conv2d en el encoder")

    @staticmethod
    def _set_first_conv(encoder, encoder_name: str, new_conv: nn.Conv2d):
        """Reemplaza el primer layer conv del encoder."""
        # Para ResNet en timm: encoder.conv1
        if hasattr(encoder, 'conv1'):
            encoder.conv1 = new_conv
        else:
            # Búsqueda genérica
            for name, module in encoder.named_children():
                if isinstance(module, nn.Conv2d):
                    setattr(encoder, name, new_conv)
                    return


class VigorScoreHead(nn.Module):
    """
    Cabeza de pooling para computar un score global 0-100.
    Se puede añadir sobre el PlantVigorUNet si se necesita clasificación global.
    """

    def __init__(self):
        super().__init__()

    def forward(self, vigor_map: torch.Tensor, mask: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            vigor_map: (B, 1, H, W) en [0, 1]
            mask:      (B, 1, H, W) binaria — promediar solo sobre píxeles de planta

        Returns:
            score: (B,) en [0, 100]
        """
        if mask is not None:
            mask_f = mask.float()
            score = (vigor_map * mask_f).sum(dim=[1, 2, 3]) / (mask_f.sum(dim=[1, 2, 3]) + 1e-6)
        else:
            score = vigor_map.mean(dim=[1, 2, 3])
        return score.squeeze(1) * 100.0


def build_model(config: dict) -> PlantVigorUNet:
    """Factory para construir el modelo desde config YAML."""
    return PlantVigorUNet(
        in_channels=config.get("in_channels", 8),
        out_channels=config.get("out_channels", 1),
        encoder_name=config.get("encoder", "resnet34"),
        pretrained=config.get("pretrained_encoder", True),
    )