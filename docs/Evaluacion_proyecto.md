# ¿Es apto el proyecto de reconocimiento de letras mediante una CNN?

**Sí.** Sign Language MNIST permite abordar los diez criterios de la rúbrica de diciembre de 2026 con una CNN pequeña y una demostración que cabe en diez minutos. La principal ventaja es que podemos adaptar el ejemplo de clase y dedicar tiempo a explicar los resultados. Esta valoración es previa al entrenamiento.

**Pregunta experimental:** con la misma CNN y el mismo presupuesto de entrenamiento, ¿qué configuración de optimizador obtiene mejor rendimiento en validación y qué letras confunde el modelo seleccionado?

## Aplicación de la rúbrica

### 01. Definición del problema

Clasificar una imagen de una mano en una de 24 letras estáticas del alfabeto manual de la lengua de signos americana (ASL). Una aplicación posible es dar feedback durante el aprendizaje del alfabeto. El sistema no traduce conversaciones ni reconoce las letras J y Z, que requieren movimiento.

### 02. Arquitectura

Una CNN aprovecha la proximidad entre píxeles y comparte filtros para reconocer contornos y posiciones de los dedos en distintas zonas. Un perceptrón multicapa sobre píxeles aplanados no incorpora esa estructura espacial. Cada imagen tiene una sola etiqueta, por lo que no hace falta localizar objetos con YOLO.

| Capa propuesta | Dimensiones de salida |
|---|---|
| Entrada en escala de grises | 28 × 28 × 1 |
| Conv2D, 32 filtros de 3 × 3, `same`, ReLU | 28 × 28 × 32 |
| MaxPooling 2 × 2 | 14 × 14 × 32 |
| Conv2D, 64 filtros de 3 × 3, `same`, ReLU | 14 × 14 × 64 |
| MaxPooling 2 × 2 | 7 × 7 × 64 |
| Flatten | 3.136 |
| Densa con ReLU y Dropout del 30 % | 64 |
| Densa con Softmax | 24 probabilidades |

### 03. Dataset y preprocesamiento

[Sign Language MNIST en Kaggle](https://www.kaggle.com/datasets/datamunge/sign-language-mnist) · CC0, dominio público. Contiene 27.455 imágenes de entrenamiento y 7.172 de test. Cada fila del CSV incluye una etiqueta y 784 intensidades de píxel.

- Mostrar ejemplos, contar imágenes por clase en cada partición y comprobar valores ausentes y duplicados entre particiones.
- Dividir los píxeles por 255 y reorganizarlos como `28 × 28 × 1`. No hace falta interpolar ni cambiar la resolución.
- **Recodificar las etiquetas:** los índices originales van de 0 a 24, pero falta el 9 (J). Restar 1 a los mayores que 9 para obtener índices de 0 a 23. Conservar la correspondencia inversa para mostrar las letras.
- Reservar el 20 % del entrenamiento para validación estratificada: 21.964 imágenes para entrenar y 5.491 para validar. Mantener aparte las 7.172 de test.

### 04. Configuración y entrenamiento

Usar entropía cruzada categórica dispersa porque las etiquetas son enteras. Probar Adam (`0,001`), RMSprop (`0,001`) y SGD (`0,01`) como puntos de partida, con lotes de 64 y un máximo de 10 épocas para limitar el tiempo. Usar inicialización He en las capas ReLU y Glorot en la salida.

Mantener las mismas particiones, pesos iniciales y orden de ejemplos. Como las tasas difieren, comparar **configuraciones completas** y limitar las conclusiones a los valores probados. Si falta tiempo, priorizar Adam y SGD.

### 05. Mejora y generalización

Aplicar Dropout para reducir la dependencia de neuronas concretas. Detener el entrenamiento tras dos épocas sin mejora de la pérdida de validación y restaurar los mejores pesos. Si las curvas muestran sobreajuste y queda tiempo, probar pequeños desplazamientos solo en entrenamiento.

### 06. Resultados y evaluación experimental

Presentar las curvas de pérdida y exactitud de entrenamiento y validación. Comparar en una tabla la mejor pérdida de validación, la exactitud en esa época y el tiempo de cada ejecución. Seleccionar por menor pérdida de validación. Evaluar el modelo elegido una sola vez en test con exactitud, F1 macro y matriz de confusión normalizada por clase real. El F1 macro da el mismo peso a cada letra.

### 07. Análisis crítico

Identificar las dos letras que más se confunden y mostrar errores reales junto a ejemplos correctos. Examinar si se distinguen por detalles que se pierden a 28 × 28 píxeles. El conjunto contiene variantes aumentadas de imágenes originales: una partición aleatoria puede situar imágenes muy parecidas en entrenamiento y validación. El resultado no demuestra por sí solo que el modelo funcione con personas o fondos nuevos. Como mejora, evaluar con fotografías propias de participantes distintos.

### 08. Implementación y reproducibilidad

Partir de [`docs/CNN_MNIST_Keras.py`](docs/CNN_MNIST_Keras.py). **Corregir un detalle del ejemplo:** en la línea 134 se usa el test como validación. Sustituirlo por `(X_val, Y_val)` antes de comparar configuraciones. Documentar la descarga, las versiones de Python y dependencias, la semilla 42, el hardware y el comando de ejecución. Guardar modelo, historial y mapa de letras.

### 09. Presentación y demostración

| Tiempo | Contenido |
|---|---|
| 0:00–1:00 | Problema y ejemplo visual |
| 1:00–2:30 | Dataset, clases y particiones |
| 2:30–4:30 | Arquitectura y justificación |
| 4:30–6:00 | Entrenamiento y comparación |
| 6:00–8:00 | Curvas, métricas y errores |
| 8:00–9:00 | Demo con el modelo guardado: un acierto y un fallo del test |
| 9:00–10:00 | Conclusiones y límites |

Preparar la demo en local con dos imágenes ya seleccionadas y una captura de respaldo. Reservar los cinco minutos posteriores para preguntas.

### 10. Defensa individual

Cada integrante debería poder explicar, con los resultados delante:

- **¿Para qué separar validación y test?** La validación guía decisiones; el test estima el rendimiento tras tomarlas.
- **¿Por qué hay 24 salidas si aparece la etiqueta 24?** Los índices originales tienen un hueco y se recodifican antes de entrenar.
- **¿El mejor optimizador es siempre el mismo?** El experimento solo compara estas tasas, esta inicialización y este presupuesto de entrenamiento.
- **¿Funcionaría con una webcam?** Habría que comprobarlo con imágenes externas y condiciones de captura distintas.
