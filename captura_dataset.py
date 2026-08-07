"""
captura_dataset.py — Captura imágenes para el dataset con la webcam.

Uso:
  python src/captura_dataset.py --clase ok
  python src/captura_dataset.py --clase defecto

Controles:
  ESPACIO  → captura foto
  Q        → salir

Las imágenes se guardan en dataset/ok/ o dataset/defecto/ con nombre
único basado en timestamp.
"""

import cv2
import os
import argparse
from datetime import datetime


def capturar(clase: str, carpeta_base: str = "dataset"):
    carpeta = os.path.join(carpeta_base, clase)
    os.makedirs(carpeta, exist_ok=True)

    # Contar imágenes existentes
    existentes = len([f for f in os.listdir(carpeta) if f.endswith((".jpg", ".png"))])
    print(f"\n{'='*50}")
    print(f"  CAPTURA DE DATASET — Clase: {clase.upper()}")
    print(f"  Imágenes existentes: {existentes}")
    print(f"  Carpeta: {carpeta}")
    print(f"{'='*50}")
    print(f"  ESPACIO → capturar foto")
    print(f"  Q       → salir")
    print(f"{'='*50}\n")

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("ERROR: No se pudo abrir la cámara.")
        return

    # Intentar poner resolución 1080p
    cap.set(cv2.CAP_PROP_FRAME_WIDTH, 1920)
    cap.set(cv2.CAP_PROP_FRAME_HEIGHT, 1080)

    contador = existentes

    while True:
        ret, frame = cap.read()
        if not ret:
            print("ERROR: No se pudo leer frame de la cámara.")
            break

        # Mostrar frame con info
        display = frame.copy()
        texto = f"Clase: {clase.upper()} | Capturadas: {contador} | ESPACIO=foto Q=salir"
        cv2.putText(display, texto, (10, 30), cv2.FONT_HERSHEY_SIMPLEX,
                    0.7, (0, 255, 0), 2)
        cv2.imshow("Captura Dataset", display)

        tecla = cv2.waitKey(1) & 0xFF

        if tecla == ord(" "):
            timestamp = datetime.now().strftime("%Y%m%d_%H%M%S_%f")
            nombre = f"{clase}_{timestamp}.jpg"
            ruta = os.path.join(carpeta, nombre)
            cv2.imwrite(ruta, frame)
            contador += 1
            print(f"  [✓] Captura {contador}: {nombre}")

        elif tecla == ord("q") or tecla == ord("Q"):
            break

    cap.release()
    cv2.destroyAllWindows()
    print(f"\nTotal capturadas en esta sesión: {contador - existentes}")
    print(f"Total en '{clase}': {contador}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Captura imágenes para el dataset")
    parser.add_argument("--clase", type=str, required=True,
                        choices=["ok", "defecto"],
                        help="Clase de la imagen: 'ok' o 'defecto'")
    parser.add_argument("--carpeta", type=str, default="dataset",
                        help="Carpeta base del dataset (default: dataset)")
    args = parser.parse_args()
    capturar(args.clase, args.carpeta)
