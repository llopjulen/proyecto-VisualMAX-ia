"""
evaluar.py — Evalúa el modelo y genera métricas + matriz de confusión.

Genera:
  modelos/matriz_confusion.png  → imagen para la memoria LaTeX
  modelos/metricas.txt          → resumen de métricas

Uso:
  python src/evaluar.py
  python src/evaluar.py --modelo modelos/clasificador_mejor.pt --dataset dataset
"""

import os
import argparse
import numpy as np

import torch
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models

import matplotlib
matplotlib.use("Agg")  # Para generar sin display
import matplotlib.pyplot as plt
from sklearn.metrics import (
    confusion_matrix, classification_report,
    precision_score, recall_score, f1_score, accuracy_score
)


def evaluar(ruta_modelo: str, carpeta_dataset: str, carpeta_salida: str):
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Cargar modelo
    checkpoint = torch.load(ruta_modelo, map_location=device, weights_only=False)
    clases = checkpoint["clases"]

    modelo = models.resnet18(weights=None)
    modelo.fc = torch.nn.Linear(modelo.fc.in_features, len(clases))
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo = modelo.to(device)
    modelo.eval()

    # Cargar dataset completo (sin augmentation)
    transform = transforms.Compose([
        transforms.Resize((224, 224)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    dataset = datasets.ImageFolder(carpeta_dataset, transform=transform)
    loader = DataLoader(dataset, batch_size=32, shuffle=False, num_workers=4)

    # Inferencia sobre todo el dataset
    todas_predicciones = []
    todas_etiquetas = []

    with torch.no_grad():
        for imagenes, etiquetas in loader:
            imagenes = imagenes.to(device)
            salidas = modelo(imagenes)
            _, predicciones = torch.max(salidas, 1)
            todas_predicciones.extend(predicciones.cpu().numpy())
            todas_etiquetas.extend(etiquetas.numpy())

    y_true = np.array(todas_etiquetas)
    y_pred = np.array(todas_predicciones)

    # Métricas
    acc = accuracy_score(y_true, y_pred)
    prec = precision_score(y_true, y_pred, average="binary", pos_label=0)
    rec = recall_score(y_true, y_pred, average="binary", pos_label=0)
    f1 = f1_score(y_true, y_pred, average="binary", pos_label=0)
    reporte = classification_report(y_true, y_pred, target_names=clases)

    print("\n" + "=" * 50)
    print("  RESULTADOS DE EVALUACIÓN")
    print("=" * 50)
    print(f"  Accuracy:  {acc:.4f}")
    print(f"  Precision: {prec:.4f}")
    print(f"  Recall:    {rec:.4f}")
    print(f"  F1-Score:  {f1:.4f}")
    print("=" * 50)
    print(reporte)

    # Guardar métricas en texto
    os.makedirs(carpeta_salida, exist_ok=True)
    ruta_metricas = os.path.join(carpeta_salida, "metricas.txt")
    with open(ruta_metricas, "w") as f:
        f.write(f"Accuracy:  {acc:.4f}\n")
        f.write(f"Precision: {prec:.4f}\n")
        f.write(f"Recall:    {rec:.4f}\n")
        f.write(f"F1-Score:  {f1:.4f}\n\n")
        f.write(reporte)
    print(f"Métricas guardadas en: {ruta_metricas}")

    # Matriz de confusión
    cm = confusion_matrix(y_true, y_pred)
    fig, ax = plt.subplots(figsize=(6, 5))
    im = ax.imshow(cm, interpolation="nearest", cmap=plt.cm.Blues)
    ax.figure.colorbar(im, ax=ax)
    ax.set(xticks=[0, 1], yticks=[0, 1],
           xticklabels=clases, yticklabels=clases,
           xlabel="Predicción", ylabel="Real",
           title="Matriz de Confusión")

    # Poner números dentro de las celdas
    thresh = cm.max() / 2.0
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            ax.text(j, i, format(cm[i, j], "d"),
                    ha="center", va="center",
                    color="white" if cm[i, j] > thresh else "black",
                    fontsize=16)

    fig.tight_layout()
    ruta_cm = os.path.join(carpeta_salida, "matriz_confusion.png")
    fig.savefig(ruta_cm, dpi=150)
    print(f"Matriz de confusión guardada en: {ruta_cm}")
    plt.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Evaluar modelo")
    parser.add_argument("--modelo", type=str, default="modelos/clasificador_mejor.pt")
    parser.add_argument("--dataset", type=str, default="dataset")
    parser.add_argument("--salida", type=str, default="modelos")
    args = parser.parse_args()
    evaluar(args.modelo, args.dataset, args.salida)
