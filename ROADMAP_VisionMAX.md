# Sistema de Inspección Visual con IA para Línea de Envasado

> Detección automática de defectos (botellas sucias/deformes, cajas dañadas) en una cinta transportadora, con expulsión robótica de las piezas defectuosas. Visión artificial + automatización industrial + integración OT/IT.

---

## 1. Visión general (la arquitectura)

```
[Cámara] → [PC con GPU: inferencia IA] → decisión OK/DEFECTO
                                              │
                              MQTT / Serie    ▼
                                         [ESP32] → control de cinta (motor)
                                                 → brazo/servo de expulsión
```

El cerebro (la IA) corre en tu PC con la 5060 Ti. El ESP32 es el "músculo" que mueve la cinta y aparta lo defectuoso. Todo lo que ya sabes de ESP32 y control se reutiliza aquí.

---

## 2. Lo que necesitas

### Ya tienes
- **PC con RTX 5060 Ti 16 GB** → aquí entrenas e infieres. Perfecto para CUDA/PyTorch.
- **MacBook M3 Pro** → desarrollo, escritura de la memoria en LaTeX, edición de vídeo del demo.

### Hardware a comprar (gama demo, barato)
- **Cámara**: webcam 1080p decente (Logitech C920 o similar) para empezar. Más adelante, cámara industrial si quieres subir nivel.
- **ESP32** (ya tienes, o uno más).
- **Cinta transportadora pequeña**: kit DIY o impresa en 3D + motor DC con reductora o motor paso a paso (NEMA 17).
- **Driver de motor**: L298N (DC) o A4988/DRV8825 (paso a paso).
- **Sistema de expulsión**: brazo de 4-6 servos (kit barato tipo MeArm/SunFounder) **o**, más simple y fiable para demo, un **pistón/empujador con un servo** que tira la pieza fuera de la cinta. Empieza por el empujador, es menos puntos de fallo.
- **Fuente de alimentación** adecuada para motor + servos (no tires de la del ESP32).
- **Material para el dataset**: botellas/cajas reales, unas en buen estado y otras que ensucias/abollas a propósito.

### Software (stack)
- **Python 3.11+**, entorno con `venv` o `conda`.
- **PyTorch** con CUDA (para la 5060 Ti).
- **Ultralytics YOLO** (v8/v11) para detección.
- **OpenCV** para captura y preprocesado de vídeo.
- **Roboflow** o **LabelImg / Label Studio** para etiquetar el dataset.
- **FastAPI** (opcional, fase avanzada) para exponer la inferencia como servicio.
- **paho-mqtt** o comunicación serie para hablar con el ESP32.
- **Arduino IDE / PlatformIO** para el firmware del ESP32 (C/C++).
- **Git + GitHub** desde el día 1.
- **LaTeX** (Overleaf o local con TeXLive) para la memoria.

---

## 3. La ruta (por fases)

### Fase 0 — Setup (2-3 días)
- Instala PyTorch con CUDA y verifica que la GPU se detecta (`torch.cuda.is_available()`).
- Crea el repo en GitHub con estructura limpia (ver sección 5).
- Crea el proyecto de Overleaf para la memoria.
- Captura las primeras 20-30 fotos de prueba con la webcam para validar el pipeline.

### Fase 1 — Clasificador (transfer learning) (2-3 semanas)
**Objetivo**: que el ordenador diga OK / DEFECTO sobre una imagen.
1. **Monta el dataset**: cientos de fotos (mínimo 200-300 por clase para empezar), variando posición, luz y fondo. El 80% del trabajo de ML está aquí, no en el modelo.
2. **Etiqueta** (en clasificación basta con carpetas `ok/` y `defecto/`).
3. **Transfer learning** con ResNet18/EfficientNet preentrenada en PyTorch: congela capas, reentrena la cabeza.
4. **Evalúa**: accuracy, precision, recall, **matriz de confusión**. Aquí aprendes overfitting, data augmentation, split train/val/test.
5. **Demo**: script que coge la webcam en vivo y pinta "OK" o "DEFECTO" en pantalla.

> Hito: tienes IA funcionando sin tocar hardware todavía.

### Fase 2 — Detección en tiempo real con YOLO (2 semanas)
**Objetivo**: no solo "hay defecto" sino *dónde* y *qué*, en vídeo a tiempo real.
1. Re-etiqueta el dataset con **bounding boxes** (Roboflow facilita esto).
2. Entrena **YOLOv8/v11** con tus datos.
3. Inferencia en vivo sobre el vídeo de la webcam: cajas + clase + confianza, a FPS decentes con tu GPU.
4. Graba el demo (1-2 min). Súbelo. **Este es el vídeo que impresiona.**

> Hito: demo de visión artificial industrial real en tu portfolio.

### Fase 3 — Montaje físico + integración (3-4 semanas)
**Objetivo**: cerrar el lazo: la IA decide, el hardware actúa.
1. Monta la cinta + motor y haz que arranque/pare desde el ESP32.
2. Firmware ESP32 (C/C++): recibe por MQTT/serie un comando "EXPULSAR" y mueve el servo/empujador. Gestiona WiFi con reconexión, sin librerías mágicas.
3. Conecta: PC detecta defecto → publica mensaje → ESP32 lo recibe → expulsa la pieza.
4. Ajusta **timing**: la pieza tarda X en llegar al punto de expulsión desde que la cámara la ve. Esto es lo más entretenido de calibrar.

> Hito: sistema completo funcionando de punta a punta. Integración OT/IT + IA.

### Fase 4 — Pulido, dashboard y cierre (1-2 semanas)
- Dashboard opcional (FastAPI + web propia, o Node-RED/Grafana) con conteo de piezas OK/defectuosas, % de rechazo, histórico.
- Limpieza de código, README final, documentación.
- Vídeo final del proyecto completo.
- Cierre de la memoria LaTeX.

---

## 4. La memoria en LaTeX (en paralelo desde el día 1)

No la dejes para el final. Vas escribiendo según avanzas. Estructura sugerida:

1. **Portada** + índice + resumen/abstract.
2. **Introducción**: problema (control de calidad manual es lento y caro), objetivos, motivación.
3. **Estado del arte**: visión artificial en industria, YOLO, control de calidad automatizado.
4. **Análisis y diseño**: arquitectura del sistema, diagrama de bloques, decisiones técnicas.
5. **Desarrollo**:
   - Construcción del dataset (con fotos de ejemplo).
   - Entrenamiento y resultados (gráficas de loss, matriz de confusión, métricas).
   - Firmware y montaje (esquemas de conexión, fotos).
   - Integración.
6. **Pruebas y resultados**: tasa de acierto, FPS, casos límite, fallos.
7. **Conclusiones y líneas futuras**.
8. **Bibliografía** (usa BibTeX) y **anexos** (código relevante).

**Tips LaTeX**: usa `graphicx` para imágenes, `listings` o `minted` para código, `booktabs` para tablas limpias, `siunitx` para unidades, y un repositorio de figuras bien organizado. Captura **todo** mientras trabajas: gráficas de entrenamiento, fotos del montaje, capturas de la detección. Una memoria con imágenes reales vale el doble.

---

## 5. GitHub (estructura del repo)

```
inspeccion-visual-ia/
├── README.md            ← con GIF/vídeo del demo arriba del todo
├── LICENSE
├── requirements.txt
├── dataset/             ← NO subir las imágenes pesadas (usa .gitignore + enlace)
├── notebooks/           ← experimentos de entrenamiento
├── src/
│   ├── train.py
│   ├── inference.py
│   ├── camera.py
│   └── mqtt_bridge.py
├── firmware/
│   └── esp32_actuador/  ← código Arduino/PlatformIO
├── docs/                ← diagramas, esquemas
└── memoria/             ← (o repo aparte) la LaTeX
```

**Reglas de oro del repo**:
- README con vídeo/GIF arriba. Lo primero que ve cualquiera (reclutador o cliente) decide si sigue mirando.
- Commits frecuentes y con sentido. Cuenta una historia.
- `.gitignore` para no subir datasets pesados ni `__pycache__`.
- Cada fase = un post en LinkedIn explicando qué hiciste y qué problema resuelve.

---

## 6. Calendario orientativo (verano)

| Periodo | Foco |
|---|---|
| Finales junio | Fase 0 + arranque Fase 1 |
| Julio | Fase 1 completa + Fase 2 |
| Agosto | Fase 3 (montaje e integración) |
| Septiembre | Fase 4 (pulido, dashboard, memoria final, vídeos) |

En paralelo todo el verano: memoria LaTeX, commits a GitHub, y 1 post de LinkedIn por hito.

---

## 7. Para aprender IA de verdad (no solo "usar YOLO")

Acompaña el proyecto con base teórica para entender lo que haces:
- **fast.ai** (Practical Deep Learning) — muy aplicado, encaja perfecto con este proyecto.
- **Andrew Ng / DeepLearning.AI** — fundamentos de ML y deep learning.
- Entiende de verdad: qué es una CNN, qué hace el transfer learning, qué significan precision/recall, por qué hace falta data augmentation, qué es el overfitting y cómo lo detectas.

---

**Regla maestra del verano**: proyecto acabado y publicado > proyecto perfecto a medias. Cada fase tiene un hito visible. Dale caña.
