"""
entrenar.py — Entrena un clasificador OK/DEFECTO con transfer learning.

Usa ResNet18 preentrenada en ImageNet. Congela las capas convolucionales
y reentrena solo la cabeza (fully connected) con tus imágenes.

Estructura esperada del dataset:
  dataset/
    ok/        → imágenes de productos buenos
    defecto/   → imágenes de productos defectuosos

Uso:
  python src/entrenar.py
  python src/entrenar.py --epocas 30 --batch 16 --lr 0.001

Genera:
  modelos/clasificador_mejor.pt  → mejores pesos
  modelos/historial.json         → métricas por época (para graficar)
"""

import os
import json
import time
import copy
import argparse

import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader
from torchvision import datasets, transforms, models


def crear_dataloaders(carpeta_dataset: str, batch_size: int, img_size: int = 224):
    """
    Carga el dataset, aplica data augmentation al train y normalización
    estándar de ImageNet a ambos splits.
    """
    # Data augmentation para train: variamos para que el modelo generalice
    transform_train = transforms.Compose([
        transforms.Resize((img_size + 32, img_size + 32)),
        transforms.RandomCrop(img_size),
        transforms.RandomHorizontalFlip(),
        transforms.RandomRotation(15),
        transforms.ColorJitter(brightness=0.3, contrast=0.3, saturation=0.2),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],   # Media de ImageNet
                             [0.229, 0.224, 0.225]),   # Std de ImageNet
    ])

    # Validación: solo resize y normalización (sin augmentation)
    transform_val = transforms.Compose([
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])

    # Cargar dataset completo
    dataset_completo = datasets.ImageFolder(carpeta_dataset)
    clases = dataset_completo.classes
    print(f"\nClases encontradas: {clases}")
    print(f"Total imágenes: {len(dataset_completo)}")

    targets = dataset_completo.targets
    contador_defecto = targets.count(0)
    contador_ok = targets.count(1)
    total = contador_defecto + contador_ok
    num_clases = 2 #defecto y ok

    peso_defecto = total /(num_clases * contador_defecto)
    peso_ok = total / (num_clases *contador_ok)
    print(f"Peso defecto: {peso_defecto:.2f} | Peso ok: {peso_ok:.2f}")



    # Dividir 80% train / 20% val
    total = len(dataset_completo)
    n_train = int(0.8 * total)
    n_val = total - n_train

    train_dataset, val_dataset = torch.utils.data.random_split(
        dataset_completo, [n_train, n_val],
        generator=torch.Generator().manual_seed(42)
    )

    # Aplicar transforms distintos a cada split
    train_dataset.dataset = datasets.ImageFolder(carpeta_dataset, transform=transform_train)
    val_dataset_con_transform = datasets.ImageFolder(carpeta_dataset, transform=transform_val)

    # Usar los mismos índices pero con el transform de val
    train_loader = DataLoader(
        torch.utils.data.Subset(
            datasets.ImageFolder(carpeta_dataset, transform=transform_train),
            train_dataset.indices
        ),
        batch_size=batch_size, shuffle=True, num_workers=4, pin_memory=True
    )

    val_loader = DataLoader(
        torch.utils.data.Subset(
            val_dataset_con_transform,
            val_dataset.indices
        ),
        batch_size=batch_size, shuffle=False, num_workers=4, pin_memory=True
    )

    print(f"Train: {n_train} imágenes | Val: {n_val} imágenes\n")
    return train_loader, val_loader, clases, peso_defecto, peso_ok


def crear_modelo(num_clases: int, congelar: bool = True):
    """
    Carga ResNet18 preentrenada y modifica la última capa para nuestras clases.
    Si congelar=True, solo se entrena la capa final (transfer learning).
    """
    modelo = models.resnet18(weights="IMAGENET1K_V1")

    if congelar:
        for param in modelo.parameters():
            param.requires_grad = False

    # Sustituir la capa final
    num_features = modelo.fc.in_features
    modelo.fc = nn.Linear(num_features, num_clases)

    return modelo


def entrenar_modelo(modelo, train_loader, val_loader, device,
                    epocas: int = 20, lr: float = 0.001,
                    peso_defecto: float = 1.0, peso_ok: float = 1.0):
    """
    Bucle de entrenamiento con early stopping implícito (guarda el mejor modelo).
    """
    pesos_clases = torch.tensor([peso_defecto, peso_ok]).to(device)
    criterio = nn.CrossEntropyLoss(weight=pesos_clases)

    # Solo optimizamos los parámetros que requieren gradiente
    parametros = [p for p in modelo.parameters() if p.requires_grad]
    optimizador = optim.Adam(parametros, lr=lr)

    # Reducir lr si val_loss se estanca
    scheduler = optim.lr_scheduler.ReduceLROnPlateau(
        optimizador, mode="min", factor=0.5, patience=3
    )

    modelo = modelo.to(device)
    mejor_acc = 0.0
    mejor_pesos = None
    historial = {"train_loss": [], "val_loss": [], "train_acc": [], "val_acc": []}

    print(f"Entrenando en: {device}")
    print(f"Épocas: {epocas} | LR: {lr}")
    print(f"Parámetros entrenables: {sum(p.numel() for p in parametros):,}")
    print("=" * 60)

    for epoca in range(epocas):
        inicio = time.time()

        # ---- TRAIN ----
        modelo.train()
        train_loss = 0.0
        train_aciertos = 0
        train_total = 0

        for imagenes, etiquetas in train_loader:
            imagenes = imagenes.to(device)
            etiquetas = etiquetas.to(device)

            optimizador.zero_grad()
            salidas = modelo(imagenes)
            loss = criterio(salidas, etiquetas)
            loss.backward()
            optimizador.step()

            train_loss += loss.item() * imagenes.size(0)
            _, predicciones = torch.max(salidas, 1)
            train_aciertos += (predicciones == etiquetas).sum().item()
            train_total += etiquetas.size(0)

        train_loss /= train_total
        train_acc = train_aciertos / train_total

        # ---- VALIDACION ----
        modelo.eval()
        val_loss = 0.0
        val_aciertos = 0
        val_total = 0

        with torch.no_grad():
            for imagenes, etiquetas in val_loader:
                imagenes = imagenes.to(device)
                etiquetas = etiquetas.to(device)

                salidas = modelo(imagenes)
                loss = criterio(salidas, etiquetas)

                val_loss += loss.item() * imagenes.size(0)
                _, predicciones = torch.max(salidas, 1)
                val_aciertos += (predicciones == etiquetas).sum().item()
                val_total += etiquetas.size(0)

        val_loss /= val_total
        val_acc = val_aciertos / val_total

        scheduler.step(val_loss)

        # Guardar historial
        historial["train_loss"].append(train_loss)
        historial["val_loss"].append(val_loss)
        historial["train_acc"].append(train_acc)
        historial["val_acc"].append(val_acc)

        # Guardar mejor modelo
        if val_acc > mejor_acc:
            mejor_acc = val_acc
            mejor_pesos = copy.deepcopy(modelo.state_dict())
            marca = " ★ MEJOR"
        else:
            marca = ""

        elapsed = time.time() - inicio
        print(f"Época {epoca+1:3d}/{epocas} | "
              f"Train Loss: {train_loss:.4f} Acc: {train_acc:.4f} | "
              f"Val Loss: {val_loss:.4f} Acc: {val_acc:.4f} | "
              f"{elapsed:.1f}s{marca}")

    print("=" * 60)
    print(f"Mejor accuracy en validación: {mejor_acc:.4f}")

    # Cargar mejores pesos
    modelo.load_state_dict(mejor_pesos)
    return modelo, historial


def main():
    parser = argparse.ArgumentParser(description="Entrena clasificador OK/DEFECTO")
    parser.add_argument("--dataset", type=str, default="dataset",
                        help="Carpeta del dataset (default: dataset)")
    parser.add_argument("--epocas", type=int, default=20,
                        help="Número de épocas (default: 20)")
    parser.add_argument("--batch", type=int, default=32,
                        help="Tamaño del batch (default: 32)")
    parser.add_argument("--lr", type=float, default=0.001,
                        help="Learning rate (default: 0.001)")
    parser.add_argument("--salida", type=str, default="modelos",
                        help="Carpeta para guardar el modelo (default: modelos)")
    args = parser.parse_args()

    # Crear carpeta de salida
    os.makedirs(args.salida, exist_ok=True)

    # Detectar dispositivo
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    # Cargar datos
    train_loader, val_loader, clases, peso_defecto, peso_ok = crear_dataloaders(args.dataset, args.batch)

    # Crear modelo
    modelo = crear_modelo(num_clases=len(clases), congelar=True)

    # Entrenar
    modelo, historial = entrenar_modelo(
        modelo, train_loader, val_loader, device,
        epocas=args.epocas, lr=args.lr,
        peso_defecto=peso_defecto, peso_ok=peso_ok
    )

    # Guardar modelo
    ruta_modelo = os.path.join(args.salida, "clasificador_mejor.pt")
    torch.save({
        "model_state_dict": modelo.state_dict(),
        "clases": clases,
        "accuracy": max(historial["val_acc"]),
    }, ruta_modelo)
    print(f"\nModelo guardado en: {ruta_modelo}")

    # Guardar historial
    ruta_historial = os.path.join(args.salida, "historial.json")
    with open(ruta_historial, "w") as f:
        json.dump(historial, f, indent=2)
    print(f"Historial guardado en: {ruta_historial}")


if __name__ == "__main__":
    main()
