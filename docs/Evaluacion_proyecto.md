# PictoCNN: reconocimiento de dibujos a mano mediante una CNN

El proyecto clasifica un dibujo en una de diez categorías: manzana, pez, casa, árbol, estrella, paraguas, gafas, bicicleta, flor y gato. Usa las redes de clase (MLP y CNN, Tema 4) en PyTorch y una interfaz web para entrenar y dibujar en directo.

**Resultado:** 96,67 % de exactitud y F1 macro de 0,967 en 20.000 dibujos de prueba.

**Pregunta experimental:** ¿cuánto aporta una CNN frente a un perceptrón multicapa, y qué optimizador consigue la menor pérdida de validación?

## Aplicación de la rúbrica

### 01. Definición del problema

Cada imagen contiene un solo dibujo y tiene una sola etiqueta: es un problema de clasificación de imágenes, el caso de uso natural de una CNN. El sistema siempre elige una de las diez categorías, aunque se dibuje otra cosa.

### 02. Arquitectura

Una CNN aprovecha la proximidad entre píxeles y comparte filtros para reconocer bordes y formas en distintas zonas. No hace falta localizar objetos con YOLO porque solo hay un dibujo por imagen.

| Capa | Dimensiones de salida |
|---|---|
| Entrada en escala de grises | 28 × 28 × 1 |
| Conv. 3 × 3 (32), normalización por lotes, ReLU, max pooling | 14 × 14 × 32 |
| Conv. 3 × 3 (64), normalización por lotes, ReLU, max pooling | 7 × 7 × 64 |
| Conv. 3 × 3 (128), normalización por lotes, ReLU, max pooling | 3 × 3 × 128 |
| Aplanado | 1.152 |
| Densa con ReLU y dropout del 30 % | 128 |
| Salida (softmax al predecir) | 10 probabilidades |

Tiene 241.994 parámetros entrenables.

### 03. Dataset y preprocesamiento

[Quick, Draw!](https://github.com/googlecreativelab/quickdraw-dataset), de Google, con licencia CC BY 4.0. Se descargan los primeros 22.000 dibujos de cada categoría (172 MB en total), ya reducidos a 28 × 28.

- **Particiones:** 160.000 para entrenar, 40.000 para validar y 20.000 para la prueba, con el mismo número por categoría. No hay dibujos idénticos entre desarrollo y prueba.
- **Escala:** los píxeles pasan de 0–255 a un intervalo de −1 a 1.
- **Dibujos de la web:** se centran, se escalan y se iguala el grosor del trazo para que lleguen a la red como los datos de entrenamiento.

### 04. Configuración y entrenamiento

Entropía cruzada, lotes de 128 y un máximo de 10 épocas. Se comparan Adam (`0,001`), RMSprop (`0,001`) y SGD (`0,01`) con las mismas particiones y pesos iniciales. Inicialización He en las capas con ReLU y Glorot en la salida.

### 05. Mejora y generalización

Dropout, normalización por lotes, reflejo horizontal aleatorio y parada temprana tras dos épocas sin mejora, recuperando los mejores pesos.

### 06. Resultados y evaluación experimental

| Variante (Adam, validación) | Exactitud |
|---|---|
| MLP, 8.000 dibujos por categoría | 87,97 % |
| CNN de 2 bloques, 8.000 | 95,03 % |
| CNN de 2 bloques, 18.000 | 95,91 % |
| Con normalización, reflejo y capa densa de 128 | 96,31 % |
| Con un tercer bloque | 96,93 % |

| Optimizador (red final) | Pérdida de validación | Exactitud de validación |
|---|---|---|
| **Adam** | **0,1066** | **96,76 %** |
| RMSprop | 0,1251 | 96,11 % |
| SGD | 0,1667 | 94,92 % |

### 07. Análisis crítico

Las confusiones más frecuentes son árbol → flor (58 de 2.000) y flor → árbol (43): ambos son una copa redondeada sobre un tallo. La red puede estar muy segura cuando falla. Solo se usó una semilla y los datos vienen de un único juego. Mejoras posibles: una clase «otros» o un umbral de confianza, más categorías y varias semillas.

### 08. Implementación y reproducibilidad

```
py -3.13 -m venv .venv
.venv\Scripts\python.exe -m pip install -r requirements.txt
iniciar.cmd
```

- `app.py` y `modelo.py`: aplicación, red y entrenamiento. Usa la GPU si está disponible.
- `comparar.py`: repite la comparación de las cinco variantes.
- `test_modelo.py`: comprueba la preparación de los dibujos.

### 09. Presentación y demostración

| Tiempo | Contenido |
|---|---|
| 0:00–1:25 | Problema y dataset |
| 1:25–3:35 | Particiones y arquitectura |
| 3:35–5:45 | Entrenamiento y comparación de redes |
| 5:45–7:50 | Curvas, métricas y errores |
| 7:50–9:00 | Demostración: dibujar en directo |
| 9:00–10:00 | Conclusiones y límites |

### 10. Defensa individual

- **¿Para qué separar validación y prueba?** La validación guía las decisiones; la prueba estima el rendimiento tras tomarlas.
- **¿Por qué la red no termina en softmax?** `CrossEntropyLoss` de PyTorch lo aplica internamente. Al predecir lo añadimos nosotros.
- **¿Por qué el reflejo es horizontal y no vertical?** Un pez mirando al otro lado sigue siendo un pez; una casa del revés no es un dibujo habitual.
- **¿Es Adam siempre el mejor?** El experimento solo compara estas tasas y este presupuesto de entrenamiento.
