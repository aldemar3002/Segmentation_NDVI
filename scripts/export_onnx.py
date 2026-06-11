#!/usr/bin/env python3
"""
Exporta el modelo entrenado a ONNX para despliegue embebido.

Correr:
    python scripts/export_onnx.py --checkpoint checkpoints/best.ckpt --config configs/default.yaml
"""

import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).parent.parent))

import click
import yaml
import torch
from loguru import logger

from src.training.trainer import PlantVigorModule


@click.command()
@click.option("--checkpoint", "-c", required=True)
@click.option("--config", default="configs/default.yaml")
@click.option("--output", "-o", default="checkpoints/model.onnx")
@click.option("--input-size", default="1,8,256,256", help="Batch,Channels,H,W")
@click.option("--opset", default=17)
def export_onnx(checkpoint: str, config: str, output: str, input_size: str, opset: int):
    """Exporta modelo a ONNX."""
    with open(config) as f:
        cfg = yaml.safe_load(f)

    logger.info(f"Cargando checkpoint: {checkpoint}")
    module = PlantVigorModule.load_from_checkpoint(checkpoint, config=cfg)
    model = module.model.eval().cpu()

    # Tensor dummy de entrada
    b, c, h, w = map(int, input_size.split(","))
    dummy = torch.randn(b, c, h, w)

    logger.info(f"Exportando a {output}...")
    torch.onnx.export(
        model,
        dummy,
        output,
        opset_version=opset,
        input_names=["input"],
        output_names=["vigor_map"],
        dynamic_axes={
            "input": {0: "batch", 2: "height", 3: "width"},
            "vigor_map": {0: "batch", 2: "height", 3: "width"},
        },
        do_constant_folding=True,
    )
    logger.success(f"Modelo exportado: {output}")

    # Verificar con onnxruntime
    try:
        import onnxruntime as ort
        import numpy as np
        sess = ort.InferenceSession(output, providers=["CPUExecutionProvider"])
        out = sess.run(None, {"input": dummy.numpy()})
        logger.success(f"Verificación ONNX OK. Shape de salida: {out[0].shape}")
    except ImportError:
        logger.warning("onnxruntime no instalado, saltando verificación")


if __name__ == "__main__":
    export_onnx()