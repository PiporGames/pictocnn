from pathlib import Path
from tempfile import TemporaryFile
from urllib.request import urlopen
from zipfile import ZipFile
from shutil import copyfileobj
from time import perf_counter
from base64 import b64encode
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageOps

BASE = Path(__file__).resolve().parent
DATOS = BASE / "dataset"
RESULTADOS = BASE / "resultados"
MODELO = RESULTADOS / "modelo.keras"
URL = "https://www.kaggle.com/api/v1/datasets/download/datamunge/sign-language-mnist"
LETRAS = "ABCDEFGHIKLMNOPQRSTUVWXY"  # J y Z requieren movimiento.
RECOMENDADO = dict(epocas=10, lote=64, dropout=30, paciencia=2, validacion=20,
                   semilla=42, escala="simetrica", tasas={"Adam": .001, "RMSprop": .001, "SGD": .01})


def configuracion(opciones):
    if not isinstance(opciones, dict) or opciones.keys() - RECOMENDADO.keys():
        raise ValueError("Configuración desconocida.")
    cfg = RECOMENDADO | opciones
    limites = {"epocas": (1, 50), "dropout": (0, 80), "paciencia": (0, 10),
               "validacion": (10, 30), "semilla": (0, 999999)}
    for campo, (menor, mayor) in limites.items():
        if type(cfg[campo]) is not int or not menor <= cfg[campo] <= mayor:
            raise ValueError(f"{campo.capitalize()}: introduce un entero entre {menor} y {mayor}.")
    if type(cfg["lote"]) is not int or cfg["lote"] not in (16, 32, 64, 128, 256):
        raise ValueError("Tamaño de lote no válido.")
    if cfg["escala"] not in ("simetrica", "positiva"):
        raise ValueError("Escala no válida.")
    tasas = cfg["tasas"]
    if not isinstance(tasas, dict) or not tasas or tasas.keys() - RECOMENDADO["tasas"].keys():
        raise ValueError("Selecciona al menos un optimizador válido.")
    for nombre, tasa in tasas.items():
        if type(tasa) not in (float, int) or not .000001 <= tasa <= .1:
            raise ValueError(f"Tasa de {nombre} fuera de rango.")
    return cfg


def miniatura(imagen):
    buffer = BytesIO()
    Image.fromarray(imagen[:, :, 0]).save(buffer, "PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def fuentes():
    # Kaggle incluye copias en la raíz y en subdirectorios. Admitimos ambas.
    archivos = []
    for parte in ("train", "test"):
        nombre = f"sign_mnist_{parte}"
        ruta = DATOS / nombre / f"{nombre}.csv"
        plano = DATOS / ruta.name
        archivos.append(plano if plano.is_file() else ruta)
    if not all(p.is_file() for p in archivos):
        with TemporaryFile() as tmp:
            with urlopen(URL, timeout=90) as respuesta:
                copyfileobj(respuesta, tmp)
            with ZipFile(tmp) as zip_datos:
                for ruta in archivos:
                    if ruta.is_file():
                        continue
                    entrada = next(n for n in zip_datos.namelist() if Path(n).name == ruta.name)
                    ruta.parent.mkdir(parents=True, exist_ok=True)
                    parcial = ruta.with_suffix(".part")
                    with zip_datos.open(entrada) as origen, parcial.open("wb") as destino:
                        copyfileobj(origen, destino)
                    parcial.replace(ruta)
    return archivos


def cargar(ruta):
    filas = np.loadtxt(ruta, delimiter=",", skiprows=1, dtype=np.int16)
    if filas.ndim != 2 or filas.shape[1] != 785 or filas.min() < 0 or filas.max() > 255:
        raise ValueError(f"Formato incorrecto: {ruta.name}")
    y = filas[:, 0].copy()
    if np.any((y == 9) | (y > 24)):
        raise ValueError(f"Etiqueta desconocida en {ruta.name}")
    y[y > 9] -= 1
    return filas[:, 1:].reshape(-1, 28, 28, 1).astype("uint8"), y


def consola(mensaje="", **datos):
    if mensaje:
        print(mensaje)


def entrenar(informar=consola, config=None):
    cfg = configuracion({} if config is None else config)
    epocas = cfg["epocas"]
    informar("Comprobando los archivos de Kaggle…", etapa="kaggle")
    train, test = fuentes()
    informar("Cargando las imágenes y separando la validación por letra…", etapa="datos")
    from tensorflow import keras
    from tensorflow.keras import layers as L

    x, y = cargar(train)
    # Reparto estratificado: el redondeo conserva el tamaño total de validación.
    rng = np.random.default_rng(cfg["semilla"])
    grupos = [rng.permutation(np.flatnonzero(y == i)) for i in range(len(LETRAS))]
    cuotas = np.array([len(g) * cfg["validacion"] / 100 for g in grupos])
    n = cuotas.astype(int)
    n[np.argsort(n - cuotas)[:round(cuotas.sum()) - n.sum()]] += 1
    if not n.all():
        raise ValueError("No hay suficientes imágenes de todas las letras para validar.")
    val = np.concatenate([g[:k] for g, k in zip(grupos, n)])
    tr = rng.permutation(np.setdiff1d(np.arange(len(y)), val))
    assert len(tr) and len(val) and not np.intersect1d(tr, val).size
    # Mismas seis imágenes en todas las épocas y optimizadores. Nunca se usa el test aquí.
    letras = "KRVWBL"
    muestra = x[[grupos[LETRAS.index(c)][0] for c in letras]]
    lotes = (len(tr) + cfg["lote"] - 1) // cfg["lote"]
    informar("Particiones listas.", entrenamiento=len(tr), validacion=len(val), lotes=lotes,
             muestras=[dict(real=c, imagen=miniatura(img)) for c, img in zip(letras, muestra)])

    def predicciones(red):
        probs = red(muestra, training=False).numpy()
        return [dict(letra=LETRAS[p.argmax()], confianza=float(p.max())) for p in probs]

    RESULTADOS.mkdir(exist_ok=True)
    temporal = RESULTADOS / "mejor.keras"
    historial = {}
    registro = []
    mejor = float("inf")

    for i, (opt, tasa) in enumerate(cfg["tasas"].items()):
        informar(f"Preparando {opt}…", etapa=opt, paso=i*epocas, epoca=1, lote=0,
                 predicciones=[], optimizador=opt)
        # La misma semilla reproduce los pesos iniciales y el orden de los lotes.
        keras.utils.set_random_seed(cfg["semilla"])
        escala = L.Rescaling(1 / 127.5, offset=-1) if cfg["escala"] == "simetrica" else L.Rescaling(1 / 255)
        red = keras.Sequential([
            L.Input((28, 28, 1)),
            escala,  # El modelo conserva la normalización al predecir.
            L.Conv2D(32, 3, padding="same", activation="relu", kernel_initializer="he_normal"),
            L.MaxPooling2D(),
            L.Conv2D(64, 3, padding="same", activation="relu", kernel_initializer="he_normal"),
            L.MaxPooling2D(),
            L.Flatten(),
            L.Dense(64, activation="relu", kernel_initializer="he_normal"),
            L.Dropout(cfg["dropout"] / 100),
            L.Dense(len(LETRAS), activation="softmax"),
        ])
        red.compile(getattr(keras.optimizers, opt)(learning_rate=tasa),
                    "sparse_categorical_crossentropy", metrics=["accuracy"])

        paso = i * epocas

        def empieza(epoch, logs):
            nonlocal paso
            paso = i * epocas + epoch
            informar(f"{opt} · Época {epoch+1}/{epocas}", epoca=epoch+1, lote=0)

        def avance(batch, logs):
            if (batch+1) % max(1, lotes//25) == 0 or batch+1 == lotes:
                informar(lote=batch+1, paso=paso + (batch+1)/lotes)

        def progreso(epoch, logs):
            if not all(np.isfinite(v) for v in logs.values()):
                raise ValueError("El entrenamiento es inestable. Reduce la tasa de aprendizaje.")
            registro.append(dict(opt=opt, epoca=epoch+1, **{k: float(v) for k,v in logs.items()}))
            informar(f"{opt} · Época {epoch+1}/{epocas} · Validación: {logs['val_accuracy']:.1%}",
                     paso=i*epocas+epoch+1, registro=registro.copy(), predicciones=predicciones(red))

        inicio = perf_counter()
        h = red.fit(x[tr], y[tr], validation_data=(x[val], y[val]), epochs=epocas,
                    batch_size=cfg["lote"], verbose=0, callbacks=[
                        keras.callbacks.LambdaCallback(on_epoch_begin=empieza, on_train_batch_end=avance,
                                                       on_epoch_end=progreso),
                        keras.callbacks.EarlyStopping(patience=cfg["paciencia"], restore_best_weights=True)])
        perdida = min(h.history["val_loss"])
        historial[opt] = dict(h.history, segundos=perf_counter()-inicio, tasa=tasa)
        if perdida < mejor:
            mejor, elegido = perdida, opt
            red.save(temporal)

    # El test solo se utiliza después de elegir la configuración por validación.
    informar(f"Evaluando {elegido} con el conjunto de prueba…", etapa="evaluacion",
             paso=len(historial)*epocas, predicciones=[], optimizador=elegido)
    x, y = cargar(test)
    red = keras.models.load_model(temporal, compile=False)
    pred = red.predict(x, verbose=0).argmax(axis=1)
    matriz = np.zeros((24, 24), dtype=int)
    np.add.at(matriz, (y, pred), 1)
    f1 = (2 * matriz.diagonal() / (matriz.sum(0) + matriz.sum(1))).mean()
    exactitud = float((pred == y).mean())
    informe = dict(letras=LETRAS, configuracion=cfg, entrenamiento=historial, elegido=elegido,
                   exactitud=exactitud, f1_macro=float(f1), confusion=matriz.tolist())
    (RESULTADOS / "metricas.json").write_text(json.dumps(informe, indent=2), encoding="utf8")
    # Dos ejemplos reales para probar la interfaz sin tener que convertir los CSV.
    for etiqueta in (0, 1):
        imagen = x[np.flatnonzero(y == etiqueta)[0], :, :, 0]
        Image.fromarray(imagen).save(RESULTADOS / f"{LETRAS[etiqueta]}.png")
    informar(predicciones=predicciones(red), epoca=int(np.argmin(historial[elegido]["val_loss"]))+1)
    temporal.replace(MODELO)
    return f"{elegido} · Exactitud en test: {exactitud:.2%} · F1 macro: {f1:.3f}"


def predecir(red, archivo):
    with Image.open(archivo, formats=["PNG", "JPEG"]) as imagen:
        if imagen.width * imagen.height > 20_000_000:
            raise ValueError("Imagen demasiado grande")
        gris = ImageOps.exif_transpose(imagen).convert("L")
        entrada = ImageOps.fit(gris, (28, 28), method=Image.Resampling.LANCZOS)
    pixeles = np.asarray(entrada)[:, :, None]
    probabilidades = red(pixeles[None], training=False).numpy()[0]
    opciones = [dict(letra=LETRAS[i], confianza=float(probabilidades[i]))
                for i in np.argsort(-probabilidades, kind="stable")[:3]]
    return dict(**opciones[0], opciones=opciones, entrada=miniatura(pixeles))
