#!/usr/bin/env python3
"""
Inferencia en tiempo real desde cámara RGBD.

Correr:
    python scripts/run_realtime.py --config configs/default.yaml
    python scripts/run_realtime.py --config configs/default.yaml --camera mock
    python scripts/run_realtime.py --save-video output.mp4
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import yaml
import cv2
import numpy as np
from loguru import logger

from src.capture.realsense_capture import get_camera
from src.inference.pipeline import VigorInferencePipeline
from src.visualization.heatmap import create_overlay, draw_score_badge, draw_fps


@click.command()
@click.option("--config", "-c", default="configs/default.yaml")
@click.option("--camera", default=None, help="Sobreescribir tipo de cámara (mock/realsense)")
@click.option("--save-video", default=None, help="Guardar resultado en archivo de video")
@click.option("--no-display", is_flag=True, help="Correr sin ventana (útil en headless)")
def run_realtime(config: str, camera: str | None, save_video: str | None, no_display: bool):
    """Corre el pipeline de vigor en tiempo real."""

    with open(config) as f:
        cfg = yaml.safe_load(f)

    if camera:
        cfg["camera"]["type"] = camera

    # Inicializar pipeline
    pipeline = VigorInferencePipeline.from_config(cfg)
    cam = get_camera(cfg["camera"])

    # Video writer opcional
    vw = None
    if save_video:
        w = cfg["camera"]["width"]
        h = cfg["camera"]["height"]
        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        vw = cv2.VideoWriter(save_video, fourcc, cfg["camera"]["fps"], (w * 2, h))
        logger.info(f"Guardando video en {save_video}")

    logger.info("Iniciando captura. Presiona 'q' para salir, 's' para guardar frame.")

    with cam:
        for frame in cam.stream():
            result = pipeline.process(frame)

            vigor_map = result["vigor_map"]
            score = result["score"]
            plant_mask = result["plant_mask"]
            latency = result["latency_ms"]

            # Visualización
            overlay = create_overlay(
                frame.rgb,
                vigor_map,
                plant_mask,
                alpha=cfg["visualization"]["alpha_overlay"],
                colormap=cfg["visualization"]["colormap"],
            )
            overlay = draw_score_badge(overlay, score)
            overlay = draw_fps(overlay, pipeline.avg_fps)

            panel = np.concatenate([frame.rgb, overlay], axis=1)

            if vw:
                vw.write(panel)

            if not no_display:
                cv2.imshow("Plant Vigor | RGB (izq) — Heatmap (der) | q=salir", panel)
                key = cv2.waitKey(1) & 0xFF

                if key == ord("q"):
                    logger.info("Saliendo...")
                    break
                elif key == ord("s"):
                    path = f"outputs/frame_{frame.frame_number:05d}.png"
                    Path("outputs").mkdir(exist_ok=True)
                    cv2.imwrite(path, panel)
                    logger.info(f"Frame guardado: {path}")

    if vw:
        vw.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    run_realtime()