"""
graficar.py — Genera la gráfica de pérdida y mAP del entrenamiento YOLO.

Lee runs/detect/train/results.csv (generado por Ultralytics al entrenar)
y grafica, por época:
  - Pérdida (box_loss, cls_loss, dfl_loss) de train y validación.
  - mAP50 y mAP50-95 de validación.

Genera:
  figuras/grafica_entrenamiento_yolo.png

Uso:
  python graficar.py
  python graficar.py --resultados runs/detect/train/results.csv --salida figuras
"""

import argparse
import csv
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def leer_resultados(ruta_csv: str):
    columnas = (
        "epoch",
        "train/box_loss", "train/cls_loss", "train/dfl_loss",
        "val/box_loss", "val/cls_loss", "val/dfl_loss",
        "metrics/mAP50(B)", "metrics/mAP50-95(B)",
    )
    datos = {c: [] for c in columnas}

    with open(ruta_csv, "r", newline="") as f:
        lector = csv.DictReader(f)
        lector.fieldnames = [nombre.strip() for nombre in lector.fieldnames]
        for fila in lector:
            for c in columnas:
                datos[c].append(float(fila[c]))

    return datos


def graficar(ruta_csv: str, carpeta_salida: str):
    datos = leer_resultados(ruta_csv)
    epocas = datos["epoch"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Pérdida
    ax1.plot(epocas, datos["train/box_loss"], "b-", label="train/box_loss")
    ax1.plot(epocas, datos["train/cls_loss"], "g-", label="train/cls_loss")
    ax1.plot(epocas, datos["train/dfl_loss"], "m-", label="train/dfl_loss")
    ax1.plot(epocas, datos["val/box_loss"], "b--", label="val/box_loss")
    ax1.plot(epocas, datos["val/cls_loss"], "g--", label="val/cls_loss")
    ax1.plot(epocas, datos["val/dfl_loss"], "m--", label="val/dfl_loss")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Pérdida")
    ax1.set_title("Pérdida por época")
    ax1.legend(fontsize=8)
    ax1.grid(True, alpha=0.3)

    # mAP
    ax2.plot(epocas, datos["metrics/mAP50(B)"], "r-o", markersize=3, label="mAP50")
    ax2.plot(epocas, datos["metrics/mAP50-95(B)"], "orange", marker="o", markersize=3, label="mAP50-95")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("mAP")
    ax2.set_title("mAP por época")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    fig.suptitle("Entrenamiento YOLOv8 — VisionMAX", fontsize=14, fontweight="bold")
    fig.tight_layout()

    os.makedirs(carpeta_salida, exist_ok=True)
    ruta = os.path.join(carpeta_salida, "grafica_entrenamiento_yolo.png")
    fig.savefig(ruta, dpi=150)
    print(f"Gráfica guardada en: {ruta}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Graficar pérdida y mAP del entrenamiento YOLO")
    parser.add_argument("--resultados", type=str, default="runs/detect/train/results.csv")
    parser.add_argument("--salida", type=str, default="figuras")
    args = parser.parse_args()
    graficar(args.resultados, args.salida)
