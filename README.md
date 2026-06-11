# Plant Vigor Detection

Sistema de visión computacional para detectar el **índice de vigorosidad de plantas** usando cámara RGBD. Estima proxies del NDVI (Normalized Difference Vegetation Index) a partir de imágenes RGB + profundidad mediante deep learning.

---

## Objetivo

Dado un frame de cámara RGBD (Intel RealSense D435i / Azure Kinect / similar), el sistema produce:

- **Mapa de vigor** pixel a pixel (proxy NDVI: −1 a 1)
- **Score global** de vigorosidad (0–100)
- **Mapa de zonas de estrés** (hídrico, nutricional, saludable)
- **Visualización heatmap** en tiempo real

---

## Arquitectura

```
Cámara RGBD
    │
    ▼
[Captura] ──► RGB + Profundidad + (NIR opcional)
    │
    ▼
[Preprocesamiento]
  ├─ Corrección de color/luz
  ├─ Alineación RGB ↔ profundidad
  ├─ Segmentación planta vs fondo
  └─ Cálculo de índices visibles (ExG, VARI, GLI)
    │
    ▼
[Feature Engineering]
  └─ Tensor 6-8 canales: [R, G, B, NIR_est, D, ExG, VARI, GLI]
    │
    ▼
[Modelo: U-Net Multiespectral]
  └─ Segmentación semántica → mapa de vigor
    │
    ▼
[Salidas]
  ├─ Mapa NDVI proxy
  ├─ Score de vigor 0-100
  ├─ Zonas de estrés
  └─ Visualización heatmap
```

---

## Stack tecnológico

| Componente | Tecnología |
|---|---|
| Captura | `pyrealsense2` / `pyk4a` + OpenCV |
| Procesamiento | Python 3.10+, NumPy, OpenCV, Open3D |
| Índices espectrales | scikit-image, custom |
| Modelo | PyTorch 2.x + segmentation-models-pytorch |
| Entrenamiento | PyTorch Lightning + Albumentations |
| Experimentos | MLflow |
| Despliegue | ONNX Runtime / TensorRT |
| Visualización | OpenCV, Matplotlib, Streamlit (demo) |

---

## Instalación rápida

```bash
git clone https://github.com/tu-usuario/plant-vigor.git
cd plant-vigor

python -m venv .venv
source .venv/bin/activate   # Linux/Mac
# .venv\Scripts\activate    # Windows

pip install -r requirements.txt

# (Opcional) driver RealSense
pip install pyrealsense2

python scripts/check_setup.py
```

---

## Estructura del proyecto

```
plant-vigor/
├── data/
│   ├── raw/               # Frames RGBD crudos
│   ├── processed/         # Tensores preprocesados
│   └── annotations/       # Máscaras y etiquetas de vigor
├── src/
│   ├── capture/           # Drivers de cámara RGBD
│   ├── preprocessing/     # Corrección, alineación, segmentación
│   ├── models/            # Arquitecturas de red neuronal
│   ├── training/          # Loop de entrenamiento
│   ├── inference/         # Predicción en tiempo real
│   ├── visualization/     # Heatmaps y visualización
│   └── utils/             # Utilidades comunes
├── configs/               # Configuraciones YAML
├── notebooks/             # Exploración y análisis
├── tests/                 # Tests unitarios
├── scripts/               # Scripts de utilidad
└── docs/                  # Documentación
```

---

## ⚡ Uso rápido

```bash
# Demo en tiempo real
python scripts/demo_realtime.py --camera realsense --model checkpoints/vigor_unet.ckpt

# Procesar imágenes guardadas
python scripts/run_inference.py --input data/raw/mi_planta/ --output results/

# Entrenamiento
python scripts/train.py --config configs/train_config.yaml
```

---

## Índices espectrales usados

| Índice | Fórmula | Interpretación |
|---|---|---|
| ExG | `2G − R − B` | Exceso de verde, correlaciona con clorofila |
| VARI | `(G−R)/(G+R−B)` | Vigor en luz visible, robusto a iluminación |
| GLI | `(2G−R−B)/(2G+R+B)` | Índice de hoja verde |
| NDVI proxy | modelo estimado | Proxy NIR desde RGB+D |

---

## Tests

```bash
pytest tests/ -v
```

---

## Licencia

MIT License — ver [LICENSE](LICENSE)