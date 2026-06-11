"""
Captura de frames RGB + Depth desde Intel RealSense D435i / D455.
Requiere: pip install pyrealsense2
"""

from __future__ import annotations

import numpy as np
from dataclasses import dataclass, field
from pathlib import Path
from typing import Optional

try:
    import pyrealsense2 as rs
    REALSENSE_AVAILABLE = True
except ImportError:
    REALSENSE_AVAILABLE = False

from loguru import logger


@dataclass
class RGBDFrame:
    """Contenedor para un frame RGBD capturado."""
    rgb: np.ndarray          # (H, W, 3) uint8, BGR (OpenCV convention)
    depth: np.ndarray        # (H, W) float32, valores en milímetros
    timestamp_ms: float = 0.0
    frame_number: int = 0
    metadata: dict = field(default_factory=dict)

    @property
    def height(self) -> int:
        return self.rgb.shape[0]

    @property
    def width(self) -> int:
        return self.rgb.shape[1]

    def depth_normalized(self, max_mm: float = 3000.0) -> np.ndarray:
        """Retorna depth normalizado a [0, 1]."""
        return np.clip(self.depth / max_mm, 0.0, 1.0).astype(np.float32)


class RealSenseCamera:
    """
    Wrapper para Intel RealSense.

    Uso básico:
        with RealSenseCamera(width=848, height=480, fps=30) as cam:
            for frame in cam.stream():
                process(frame)
    """

    def __init__(
        self,
        width: int = 848,
        height: int = 480,
        fps: int = 30,
        serial: Optional[str] = None,
        depth_max_mm: float = 3000.0,
        align_to_color: bool = True,
    ):
        if not REALSENSE_AVAILABLE:
            raise ImportError(
                "pyrealsense2 no está instalado. "
                "Ejecuta: pip install pyrealsense2"
            )

        self.width = width
        self.height = height
        self.fps = fps
        self.serial = serial
        self.depth_max_mm = depth_max_mm
        self.align_to_color = align_to_color

        self._pipeline: Optional[rs.pipeline] = None
        self._align: Optional[rs.align] = None
        self._running = False

    def start(self) -> None:
        """Inicia el pipeline de captura."""
        self._pipeline = rs.pipeline()
        config = rs.config()

        if self.serial:
            config.enable_device(self.serial)

        config.enable_stream(
            rs.stream.color, self.width, self.height,
            rs.format.bgr8, self.fps
        )
        config.enable_stream(
            rs.stream.depth, self.width, self.height,
            rs.format.z16, self.fps
        )

        profile = self._pipeline.start(config)
        device = profile.get_device()
        logger.info(f"RealSense conectado: {device.get_info(rs.camera_info.name)}")

        if self.align_to_color:
            self._align = rs.align(rs.stream.color)

        # Descartar frames de calentamiento
        for _ in range(30):
            self._pipeline.wait_for_frames()

        self._running = True
        logger.info(f"Captura iniciada @ {self.width}x{self.height} {self.fps}fps")

    def stop(self) -> None:
        """Detiene el pipeline."""
        if self._pipeline and self._running:
            self._pipeline.stop()
            self._running = False
            logger.info("RealSense detenida")

    def capture_frame(self) -> RGBDFrame:
        """Captura un único frame RGBD."""
        if not self._running:
            raise RuntimeError("Cámara no iniciada. Llama start() primero.")

        frames = self._pipeline.wait_for_frames()

        if self._align:
            frames = self._align.process(frames)

        color_frame = frames.get_color_frame()
        depth_frame = frames.get_depth_frame()

        if not color_frame or not depth_frame:
            raise RuntimeError("Frame incompleto recibido")

        rgb = np.asanyarray(color_frame.get_data())       # (H, W, 3) uint8
        depth = np.asanyarray(depth_frame.get_data()).astype(np.float32)

        # depth scale: unidades a mm
        depth_sensor = frames.get_profile().get_device().first_depth_sensor()
        depth_scale = depth_sensor.get_depth_scale() * 1000.0
        depth *= depth_scale

        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            timestamp_ms=frames.get_timestamp(),
            frame_number=color_frame.get_frame_number(),
        )

    def stream(self):
        """Generador que produce frames continuamente."""
        while self._running:
            yield self.capture_frame()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


class MockCamera:
    """
    Cámara simulada para desarrollo sin hardware.
    Genera frames sintéticos con gradientes de vigor.
    """

    def __init__(self, width: int = 640, height: int = 480, fps: int = 30):
        self.width = width
        self.height = height
        self.fps = fps
        self._frame_count = 0
        logger.warning("Usando MockCamera — sin hardware real")

    def start(self) -> None:
        self._running = True

    def stop(self) -> None:
        self._running = False

    def capture_frame(self) -> RGBDFrame:
        import time
        t = self._frame_count / self.fps
        self._frame_count += 1

        # RGB sintético: planta verde con variación temporal
        rgb = np.zeros((self.height, self.width, 3), dtype=np.uint8)
        yy, xx = np.mgrid[0:self.height, 0:self.width]
        mask = ((xx - self.width // 2) ** 2 + (yy - self.height // 2) ** 2) < (min(self.width, self.height) // 3) ** 2
        rgb[mask, 1] = (120 + 60 * np.sin(t + yy[mask] / 50)).clip(0, 255).astype(np.uint8)
        rgb[mask, 0] = 30
        rgb[mask, 2] = 20

        # Depth sintético: paraboloide centrado (planta más cercana al centro)
        depth = 800 + 200 * ((xx - self.width // 2) ** 2 + (yy - self.height // 2) ** 2) / (self.width * self.height) * 4
        depth = depth.astype(np.float32)

        return RGBDFrame(
            rgb=rgb,
            depth=depth,
            timestamp_ms=time.time() * 1000,
            frame_number=self._frame_count,
        )

    def stream(self):
        while self._running:
            yield self.capture_frame()

    def __enter__(self):
        self.start()
        return self

    def __exit__(self, *args):
        self.stop()


def get_camera(config: dict):
    """Factory: retorna la cámara según configuración."""
    cam_type = config.get("type", "mock")
    if cam_type == "realsense":
        return RealSenseCamera(
            width=config.get("width", 848),
            height=config.get("height", 480),
            fps=config.get("fps", 30),
            serial=config.get("serial"),
            depth_max_mm=config.get("depth_max_mm", 3000.0),
            align_to_color=config.get("align_depth", True),
        )
    elif cam_type == "mock" or cam_type == "file":
        return MockCamera(
            width=config.get("width", 640),
            height=config.get("height", 480),
        )
    else:
        raise ValueError(f"Tipo de cámara no soportado: {cam_type}")