from ultralytics import YOLO
from pathlib import Path

#YOLO("best.pt") carga los pesos entrenados. best.pt es el mejor checkpoint según la validación; 
# al lado tendrás last.pt, que es simplemente la última época. 
# Para inferencia siempre best.pt.

modelo = YOLO("runs/detect/train/weights/best.pt")  # Cargar el modelo entrenado

imagenes = sorted(Path("VisionMAX-deteccion.v1i.yolov8/valid/images").glob("*jpg"))
print(f"Encontradas {len(imagenes)} imágenes de validación")

#modelo(imagen, conf=0.25) ejecuta la detección. 
# Ese conf=0.25 es exactamente el parámetro cuya ausencia reventó la matriz de confusión 
# — aquí lo pones tú y controlas el umbral. 
# Devuelve una lista porque puedes pasarle varias imágenes de golpe; el [0] coge la primera.
resultado = modelo(imagenes[0], conf=0.25) [0]  # Realizar la detección con un umbral de confianza del 25%

#resultado.boxes es un objeto con todas las detecciones de esa imagen. resultado.names es el diccionario 
# {0: 'contaminacion', 1: 'rotura_Grande', 2: 'rotura_Pequea'} — el mapeo de índice a nombre, 
# que viene del data.yaml. 
# Lo necesitas porque el modelo internamente trabaja con números, no con texto.

print(resultado.boxes)  # Imprimir las cajas delimitadoras detectadas
print(resultado.names)  # Imprimir los nombres de las clases detectadas

print("\n--- Detecciones ---")
for caja in resultado.boxes:
    idx = int(caja.cls[0])
    nombre = resultado.names[idx]
    confianza = float(caja.conf[0])
    x1, y1, x2, y2 = caja.xyxy[0].tolist()
    print(f"{nombre}: {confianza:.0%} en ({x1:.0f}, {y1:.0f}) - ({x2:.0f}, {y2:.0f})")

print(f"\nTotal detecciones: {len(resultado.boxes)}")