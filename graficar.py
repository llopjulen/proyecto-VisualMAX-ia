"""
graficar.py — Genera gráficas de loss y accuracy del entrenamiento.

Genera:
  modelos/grafica_entrenamiento.png  → para la memoria LaTeX

Uso:
  python src/graficar.py
  python src/graficar.py --historial modelos/historial.json
"""

import json
import argparse
import os

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


def graficar(ruta_historial: str, carpeta_salida: str):
    with open(ruta_historial, "r") as f:
        h = json.load(f)

    epocas = range(1, len(h["train_loss"]) + 1)

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(12, 5))

    # Loss
    ax1.plot(epocas, h["train_loss"], "b-o", markersize=4, label="Train")
    ax1.plot(epocas, h["val_loss"], "r-o", markersize=4, label="Validación")
    ax1.set_xlabel("Época")
    ax1.set_ylabel("Loss")
    ax1.set_title("Pérdida (Loss)")
    ax1.legend()
    ax1.grid(True, alpha=0.3)

    # Accuracy
    ax2.plot(epocas, h["train_acc"], "b-o", markersize=4, label="Train")
    ax2.plot(epocas, h["val_acc"], "r-o", markersize=4, label="Validación")
    ax2.set_xlabel("Época")
    ax2.set_ylabel("Accuracy")
    ax2.set_title("Exactitud (Accuracy)")
    ax2.legend()
    ax2.grid(True, alpha=0.3)
    ax2.set_ylim(0, 1.05)

    fig.suptitle("Historial de Entrenamiento", fontsize=14, fontweight="bold")
    fig.tight_layout()

    os.makedirs(carpeta_salida, exist_ok=True)
    ruta = os.path.join(carpeta_salida, "grafica_entrenamiento.png")
    fig.savefig(ruta, dpi=150)
    print(f"Gráfica guardada en: {ruta}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Graficar historial")
    parser.add_argument("--historial", type=str, default="modelos/historial.json")
    parser.add_argument("--salida", type=str, default="modelos")
    args = parser.parse_args()
    graficar(args.historial, args.salida)
