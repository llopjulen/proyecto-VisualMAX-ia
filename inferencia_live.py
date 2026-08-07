"""
inferencia_live.py — Inferencia en tiempo real con la webcam.

Carga el modelo entrenado y clasifica cada frame de la webcam
como OK o DEFECTO, mostrando la clase y la confianza en pantalla.

Uso:
  python src/inferencia_live.py
  python src/inferencia_live.py --modelo modelos/clasificador_mejor.pt

Controles:
  Q → salir
  S → capturar screenshot
"""

import os
import argparse
from datetime import datetime

import cv2
import torch
from torchvision import transforms, models


def cargar_modelo(ruta_modelo: str, device: torch.device):
    """Carga el modelo guardado."""
    checkpoint = torch.load(ruta_modelo, map_location=device, weights_only=False)
    clases = checkpoint["clases"]

    modelo = models.resnet18(weights=None)
    modelo.fc = torch.nn.Linear(modelo.fc.in_features, len(clases))
    modelo.load_state_dict(checkpoint["model_state_dict"])
    modelo = modelo.to(device)
    modelo.eval()

    print(f"Modelo cargado: {ruta_modelo}")
    print(f"Clases: {clases}")
    print(f"Accuracy en val: {checkpoint.get('accuracy', 'N/A'):.4f}")

    return modelo, clases


def preparar_frame(frame, img_size: int = 224):
    """Convierte un frame de OpenCV (BGR) al tensor que espera el modelo."""
    transform = transforms.Compose([
        transforms.ToPILImage(),
        transforms.Resize((img_size, img_size)),
        transforms.ToTensor(),
        transforms.Normalize([0.485, 0.456, 0.406],
                             [0.229, 0.224, 0.225]),
    ])
    # OpenCV usa BGR, convertimos a RGB
    frame_rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
    tensor = transform(frame_rgb).unsqueeze(0)  # Añadir dim de batch
    return tensor


def main():
    parser = argparse.ArgumentParser(description="Inferencia en vivo")
    parser.add_argument("--modelo", type=str, default="modelos/clasificador_mejor.pt",
                        help="Ruta al modelo (default: modelos/clasificador_mejor.pt)")
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    modelo, clases = cargar_modelo(args.modelo, device)

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la cámara.")
        return

    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1280)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 720)

    print("\nInferencia en vivo — Q para salir, S para screenshot\n")

    os.makedirs("capturas", exist_ok=True)

    while True:
        ret, frame = cap.read()
        if not ret:
            break

        # Inferencia
        tensor = preparar_frame(frame).to(device)
        with torch.no_grad():
            salida = modelo(tensor)
            probabilidades = torch.softmax(salida, dim=1)
            confianza, idx = torch.max(probabilidades, 1)

        clase = clases[idx.item()]
        conf = confianza.item()

        # Colores: verde para OK, rojo para DEFECTO
        if clase == "ok":
            color = (0, 255, 0)
            texto = f"OK ({conf*100:.1f}%)"
        else:
            color = (0, 0, 255)
            texto = f"DEFECTO ({conf*100:.1f}%)"

        # Dibujar sobre el frame
        cv2.rectangle(frame, (5, 5), (350, 55), (0, 0, 0), -1)
        cv2.putText(frame, texto, (15, 42), cv2.FONT_HERSHEY_SIMPLEX,
                    1.2, color, 3)

        cv2.imshow("Inspeccion Visual - VisionMAX", frame)

        tecla = cv2.waitKey(1) & 0xFF
        if tecla == ord("q"):
            break
        elif tecla == ord("s"):
            ts = datetime.now().strftime("%Y%m%d_%H%M%S")
            ruta = f"capturas/screenshot_{ts}.jpg"
            cv2.imwrite(ruta, frame)
            print(f"Screenshot guardado: {ruta}")

    cap.release()
    cv2.destroyAllWindows()


if __name__ == "__main__":
    main()
