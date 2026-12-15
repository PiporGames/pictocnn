# PictoCNN

**Del trazo a la palabra.** Dibuja en la web y una red neuronal convolucional dice qué es: manzana, pez, casa, árbol, estrella, paraguas, gafas, bicicleta, flor o gato.

Proyecto de Aprendizaje Profundo, Universidad de Extremadura, diciembre de 2026.
Autores: Adrián Sánchez Galera y José Manuel de Torres Domínguez.

## Resultado

96,67 % de exactitud y F1 macro de 0,967 en 20.000 dibujos de prueba. La red es una CNN de tres bloques (241.994 parámetros) en PyTorch, entrenada con Adam.

## Instalación

Necesita Python 3.13. Crea el entorno virtual `.venv` e instala las dependencias:

- **Windows:** abre `setup.cmd`.
- **Linux:** ejecuta `./setup.sh`. Si no encuentra Python 3.13, usa el `python3` del sistema.

La versión de PyTorch incluye CUDA 12.8. El entorno ocupa unos 4,4 GB en Windows y 6,7 GB en Linux. Si no hay una GPU NVIDIA compatible, usa la CPU y el entrenamiento tarda más.

## Uso

Abre `iniciar.cmd` en Windows o ejecuta `./iniciar.sh` en Linux. La aplicación se muestra en <http://127.0.0.1:5050>.

- **Entrenar modelo:** descarga los dibujos la primera vez (172 MB), entrena con los optimizadores elegidos y guarda el mejor. Con una RTX 5070, los tres tardan unos 80 segundos. Al terminar, sustituye al modelo anterior.
- **Usar modelo:** reconoce lo que dibujas en el lienzo o una imagen PNG o JPEG con trazo oscuro sobre fondo claro.

El modelo y los datos no se incluyen en el repositorio. En un equipo nuevo hay que entrenar o copiar la carpeta `resultados/dibujos`.

## Archivos

| Archivo | Contenido |
|---|---|
| `setup.cmd`, `setup.sh` | Instalación en Windows y Linux |
| `iniciar.cmd`, `iniciar.sh` | Arranque en Windows y Linux |
| `app.py` | Servidor web (Flask) |
| `modelo.py` | Datos, red, entrenamiento y predicción |
| `comparar.py` | Compara un MLP con cuatro variantes de la CNN |
| `test_modelo.py` | Comprueba la preparación de los dibujos |
| `templates/`, `static/` | Interfaz y animaciones |
| `docs/` | Presentación |

## Licencia

Copyright (C) 2026 Adrián Sánchez Galera y José Manuel de Torres Domínguez.

El código es software libre, con licencia [GNU GPL versión 3](LICENSE). Se distribuye sin ninguna garantía. Los dibujos y la tipografía conservan sus propias licencias.

## Créditos

- Dibujos: [Quick, Draw! Dataset](https://github.com/googlecreativelab/quickdraw-dataset), de Google, con licencia CC BY 4.0.
- Tipografía: Manrope, con licencia OFL (`static/Manrope-OFL.txt`).
