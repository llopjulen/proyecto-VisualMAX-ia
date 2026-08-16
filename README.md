# VisionMAX

VisionMAX es un sistema de inspección visual automática con IA para líneas de
envasado industrial. Detecta defectos en productos (contaminación, roturas
grandes y pequeñas) a partir de imágenes, con el objetivo final de integrarse
en una cinta transportadora real que expulse automáticamente las piezas
defectuosas.

## Qué hace

- Detecta y localiza defectos en imágenes de producto mediante un modelo
  **YOLOv8** entrenado sobre un dataset propio (contaminación, rotura grande,
  rotura pequeña).
- Emite un veredicto **APTA** / **DEFECTUOSA** por pieza según si el modelo
  encuentra alguna detección por encima del umbral de confianza.
- Incluye scripts para capturar dataset con webcam, entrenar, evaluar,
  graficar resultados y correr inferencia en tiempo real, pensados como base
  para el pipeline completo cámara → IA → decisión → expulsión (ver
  `ROADMAP_VisionMAX.md`).

## Estructura del repo

```
detectar.py                          → inferencia sobre el set de validación (APTA/DEFECTUOSA)
entrenar.py                          → entrenamiento del clasificador
evaluar.py                           → métricas y matriz de confusión
graficar.py                          → gráficas de entrenamiento
inferencia_live.py                   → inferencia en vivo con webcam
captura_dataset.py                   → captura de imágenes para dataset
VisionMAX-deteccion.v1i.yolov8/      → dataset (train/valid/test) en formato YOLOv8
runs/detect/train/weights/best.pt    → pesos del modelo entrenado
capitulos/, main.tex                 → memoria del proyecto (LaTeX)
```

## Instalación

Requiere Python 3.10+ (probado con 3.12).

```bash
git clone https://github.com/llopjulen/proyecto-VisualMAX-ia
cd proyecto-VisualMAX-ia
python3 -m venv venv
source venv/bin/activate   # Windows: venv\Scripts\activate
pip install -r requirements.txt
```

`requirements.txt` instala PyTorch en su build genérica (CPU / MPS en Mac).
Si vas a entrenar sobre GPU NVIDIA, instala la build de PyTorch con CUDA
correspondiente a tu tarjeta antes de instalar el resto de dependencias
([pytorch.org](https://pytorch.org/get-started/locally/)).

## Uso rápido

Ejecutar la detección sobre las imágenes de validación del dataset:

```bash
python detectar.py
```

Esto recorre `VisionMAX-deteccion.v1i.yolov8/valid/images`, aplica el modelo
entrenado (`runs/detect/train/weights/best.pt`) con `conf=0.25`, imprime las
detecciones de cada imagen y su veredicto (APTA / DEFECTUOSA), y termina con
un resumen del total de piezas aptas y defectuosas.

## Stack

- **YOLOv8** (Ultralytics) — detección de objetos/defectos.
- **PyTorch** — backend de entrenamiento e inferencia.
- **OpenCV** — captura y preprocesado de vídeo/imagen.
- **Roboflow** — etiquetado y gestión del dataset.
- **scikit-learn / matplotlib** — métricas y gráficas para la memoria.

## Contexto

Este repo forma parte de un TFG/proyecto más amplio de inspección visual
industrial (cámara + IA + ESP32 + expulsión física). El plan completo por
fases está en [`ROADMAP_VisionMAX.md`](ROADMAP_VisionMAX.md).
