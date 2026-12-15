from pathlib import Path
from urllib.request import Request, urlopen
from time import perf_counter
from base64 import b64encode
from io import BytesIO
import json

import numpy as np
from PIL import Image, ImageFilter, ImageOps
import torch
from torch import nn

BASE = Path(__file__).resolve().parent
DATOS = BASE / "dataset" / "quickdraw"
RESULTADOS = BASE / "resultados" / "dibujos"
MODELO = RESULTADOS / "modelo.pt"
URL = "https://storage.googleapis.com/quickdraw_dataset/full/numpy_bitmap/{}.npy"
ARCHIVOS = ["apple", "fish", "house", "tree", "star", "umbrella", "eyeglasses", "bicycle", "flower", "cat"]
CLASES = ["Manzana", "Pez", "Casa", "Árbol", "Estrella", "Paraguas", "Gafas", "Bicicleta", "Flor", "Gato"]
POR_CLASE, PRUEBA = 22_000, 2_000
RECOMENDADO = dict(epocas=10, lote=128, dropout=30, paciencia=2, validacion=20,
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
    Image.fromarray(imagen).save(buffer, "PNG")
    return "data:image/png;base64," + b64encode(buffer.getvalue()).decode("ascii")


def fuentes():
    # Cada archivo de Google ocupa unos 100 MB. Solo se piden los primeros POR_CLASE dibujos.
    for i, nombre in enumerate(ARCHIVOS):
        ruta = DATOS / f"{nombre}.npy"
        if ruta.is_file():
            continue
        yield f"Descargando {CLASES[i].lower()} ({i+1} de {len(CLASES)})…"
        # La cabecera del formato .npy ocupa menos de 1 KB.
        peticion = Request(URL.format(nombre), headers={"Range": f"bytes=0-{POR_CLASE*784 + 1023}"})
        with urlopen(peticion, timeout=90) as respuesta:
            np.lib.format.read_magic(respuesta)
            forma, _, tipo = np.lib.format.read_array_header_1_0(respuesta)
            datos = respuesta.read(POR_CLASE * 784)
        if tipo != np.uint8 or forma[1:] != (784,) or len(datos) != POR_CLASE * 784:
            raise ValueError(f"Descarga incompleta o formato incorrecto: {nombre}")
        DATOS.mkdir(parents=True, exist_ok=True)
        parcial = ruta.with_suffix(".part")
        with parcial.open("wb") as destino:
            np.save(destino, np.frombuffer(datos, np.uint8).reshape(POR_CLASE, 784))
        parcial.replace(ruta)


def cargar(parte):
    # Los últimos PRUEBA dibujos de cada clase se reservan para el test.
    corte = slice(POR_CLASE - PRUEBA) if parte == "desarrollo" else slice(POR_CLASE - PRUEBA, None)
    x = np.concatenate([np.load(DATOS / f"{nombre}.npy")[corte] for nombre in ARCHIVOS])
    return x.reshape(-1, 28, 28), np.repeat(np.arange(len(CLASES)), len(x) // len(CLASES))


class CNN(nn.Module):
    def __init__(self, escala="simetrica", dropout=30):
        super().__init__()
        # La escala se guarda con los pesos y se aplica también al predecir.
        self.register_buffer("escala", torch.tensor([1/127.5, -1.] if escala == "simetrica" else [1/255, 0.]))
        self.caracteristicas = nn.Sequential(
            *self.bloque(1, 32),    # 28 × 28 -> 14 × 14
            *self.bloque(32, 64),   # 14 × 14 -> 7 × 7
            *self.bloque(64, 128),  # 7 × 7 -> 3 × 3
        )
        self.clasificador = nn.Sequential(
            nn.Flatten(), nn.Linear(128 * 3 * 3, 128), nn.ReLU(), nn.Dropout(dropout / 100),
            nn.Linear(128, len(CLASES)),
        )
        for capa in self.modules():
            if isinstance(capa, (nn.Conv2d, nn.Linear)):
                nn.init.kaiming_normal_(capa.weight, nonlinearity="relu")
                nn.init.zeros_(capa.bias)
        nn.init.xavier_uniform_(self.clasificador[-1].weight)

    @staticmethod
    def bloque(entrada, filtros):
        return (nn.Conv2d(entrada, filtros, kernel_size=3, padding=1), nn.BatchNorm2d(filtros),
                nn.ReLU(), nn.MaxPool2d(kernel_size=2))

    def forward(self, x):
        x = x.unsqueeze(1) * self.escala[0] + self.escala[1]
        return self.clasificador(self.caracteristicas(x))  # Sin softmax: la pérdida trabaja con logits.


def dispositivo():
    if torch.cuda.is_available():
        return torch.device("cuda")
    return torch.device("mps" if torch.backends.mps.is_available() else "cpu")


def cargar_red(ruta=MODELO):
    red = CNN()
    red.load_state_dict(torch.load(ruta, map_location="cpu"))
    return red.eval()


def salidas(red, x):
    red.eval()
    with torch.no_grad():
        return torch.cat([red(parte) for parte in x.split(1000)])


def consola(mensaje="", **datos):
    if mensaje:
        print(mensaje)


def entrenar(informar=consola, config=None):
    cfg = configuracion({} if config is None else config)
    epocas = cfg["epocas"]
    informar("Comprobando los dibujos de Quick, Draw!…", etapa="descarga")
    for mensaje in fuentes():
        informar(mensaje)
    informar("Cargando los dibujos y separando la validación por categoría…", etapa="datos")
    x, y = cargar("desarrollo")
    # Reparto estratificado: el redondeo conserva el tamaño total de validación.
    rng = np.random.default_rng(cfg["semilla"])
    grupos = [rng.permutation(np.flatnonzero(y == i)) for i in range(len(CLASES))]
    cuotas = np.array([len(g) * cfg["validacion"] / 100 for g in grupos])
    n = cuotas.astype(int)
    n[np.argsort(n - cuotas)[:round(cuotas.sum()) - n.sum()]] += 1
    if not n.all():
        raise ValueError("No hay suficientes imágenes de todas las categorías para validar.")
    val = np.concatenate([g[:k] for g, k in zip(grupos, n)])
    tr = rng.permutation(np.setdiff1d(np.arange(len(y)), val))
    assert len(tr) and len(val) and not np.intersect1d(tr, val).size
    # Mismas seis imágenes en todas las épocas y optimizadores. Nunca se usa el test aquí.
    ejemplos = ["Gato", "Bicicleta", "Pez", "Paraguas", "Manzana", "Gafas"]
    muestra = x[[grupos[CLASES.index(c)][0] for c in ejemplos]]
    lotes = (len(tr) + cfg["lote"] - 1) // cfg["lote"]
    informar("Particiones listas.", entrenamiento=len(tr), validacion=len(val), lotes=lotes,
             muestras=[dict(real=c, imagen=miniatura(img)) for c, img in zip(ejemplos, muestra)])

    # Los datos caben enteros en la GPU, así no hay que copiar cada lote.
    disp = dispositivo()
    x_tr, y_tr, x_val, y_val = (torch.from_numpy(d).to(disp) for d in (x[tr], y[tr], x[val], y[val]))
    x_muestra = torch.from_numpy(muestra).to(disp)
    perdida = nn.CrossEntropyLoss()

    def predicciones(red):
        probs = salidas(red, x_muestra).softmax(dim=1).cpu().numpy()
        return [dict(clase=CLASES[p.argmax()], confianza=float(p.max())) for p in probs]

    RESULTADOS.mkdir(parents=True, exist_ok=True)
    temporal = RESULTADOS / "mejor.pt"
    historial = {}
    registro = []
    mejor = float("inf")

    for i, (opt, tasa) in enumerate(cfg["tasas"].items()):
        informar(f"Preparando {opt}…", etapa=opt, paso=i*epocas, epoca=1, lote=0,
                 predicciones=[], optimizador=opt)
        # La misma semilla reproduce los pesos iniciales y el orden de los lotes.
        torch.manual_seed(cfg["semilla"])
        red = CNN(cfg["escala"], cfg["dropout"]).to(disp)
        optimizador = getattr(torch.optim, opt)(red.parameters(), lr=tasa)
        curvas = {k: [] for k in ("loss", "accuracy", "val_loss", "val_accuracy")}
        mejor_opt, espera = float("inf"), 0
        inicio = perf_counter()

        for epoca in range(epocas):
            informar(f"{opt} · Época {epoca+1}/{epocas}", epoca=epoca+1, lote=0)
            red.train()
            total = torch.zeros(2, device=disp)
            for j, indices in enumerate(torch.randperm(len(x_tr), device=disp).split(cfg["lote"]), 1):
                imagenes, etiquetas = x_tr[indices], y_tr[indices]
                # Aumentación: la mitad de los dibujos se refleja en horizontal.
                reflejar = torch.rand(len(indices), 1, 1, device=disp) < .5
                imagenes = torch.where(reflejar, imagenes.flip(2), imagenes)
                optimizador.zero_grad()
                logits = red(imagenes)
                error = perdida(logits, etiquetas)
                error.backward()
                optimizador.step()
                aciertos = (logits.argmax(dim=1) == etiquetas).sum()
                total += torch.stack([error.detach() * len(indices), aciertos])
                if j % max(1, lotes//25) == 0 or j == lotes:
                    informar(lote=j, paso=i*epocas + epoca + j/lotes)

            logits = salidas(red, x_val)
            medidas = [*(total / len(x_tr)).tolist(), perdida(logits, y_val).item(),
                       (logits.argmax(dim=1) == y_val).float().mean().item()]
            if not np.isfinite(medidas).all():
                raise ValueError("El entrenamiento es inestable. Reduce la tasa de aprendizaje.")
            for curva, valor in zip(curvas.values(), medidas):
                curva.append(valor)
            registro.append(dict(opt=opt, epoca=epoca+1, **dict(zip(curvas, medidas))))
            informar(f"{opt} · Época {epoca+1}/{epocas} · Validación: {medidas[3]:.1%}",
                     paso=i*epocas+epoca+1, registro=registro.copy(), predicciones=predicciones(red))

            # Parada temprana: se conservan los pesos con menor pérdida de validación.
            if medidas[2] < mejor_opt:
                mejor_opt, espera = medidas[2], 0
                if mejor_opt < mejor:
                    mejor, elegido = mejor_opt, opt
                    torch.save(red.state_dict(), temporal)
            else:
                espera += 1
                if espera >= cfg["paciencia"]:
                    break
        historial[opt] = dict(curvas, segundos=perf_counter()-inicio, tasa=tasa)

    # El test solo se utiliza después de elegir la configuración por validación.
    informar(f"Evaluando {elegido} con el conjunto de prueba…", etapa="evaluacion",
             paso=len(historial)*epocas, predicciones=[], optimizador=elegido)
    x, y = cargar("prueba")
    red = cargar_red(temporal).to(disp)
    pred = salidas(red, torch.from_numpy(x).to(disp)).argmax(dim=1).cpu().numpy()
    matriz = np.zeros((len(CLASES), len(CLASES)), dtype=int)
    np.add.at(matriz, (y, pred), 1)
    f1 = (2 * matriz.diagonal() / (matriz.sum(0) + matriz.sum(1))).mean()
    exactitud = float((pred == y).mean())
    informe = dict(clases=CLASES, configuracion=cfg, entrenamiento=historial, elegido=elegido,
                   dispositivo=str(disp), exactitud=exactitud, f1_macro=float(f1), confusion=matriz.tolist())
    (RESULTADOS / "metricas.json").write_text(json.dumps(informe, indent=2, ensure_ascii=False), encoding="utf8")
    # Un dibujo de prueba por categoría para probar la subida de imágenes.
    for etiqueta, nombre in enumerate(CLASES):
        imagen = x[np.flatnonzero(y == etiqueta)[0]]
        Image.fromarray(imagen).save(RESULTADOS / f"{nombre}.png")
    informar(predicciones=predicciones(red), epoca=int(np.argmin(historial[elegido]["val_loss"]))+1)
    temporal.replace(MODELO)
    return f"{elegido} · Exactitud en test: {exactitud:.2%} · F1 macro: {f1:.3f}"


def encuadrar(gris):
    x1, y1, x2, y2 = gris.point(lambda v: 255 * (v > 100)).getbbox()
    # En Quick, Draw! el dibujo ocupa 272 de cada 304 unidades de lado, trazo incluido.
    lado = max(x2 - x1, y2 - y1) * 304 / 272
    x, y = (x1 + x2 - lado) / 2, (y1 + y2 - lado) / 2
    tamano = max(304, round(lado))
    cuadrado = gris.transform((tamano, tamano), Image.Transform.AFFINE,
                              (lado/tamano, 0, x, 0, lado/tamano, y), resample=Image.Resampling.BILINEAR)
    return cuadrado.resize((304, 304), Image.Resampling.BOX)


def preparar(imagen):
    """Imita los mapas de Quick, Draw!: trazo blanco sobre negro, centrado y con el mismo grosor."""
    rgba = ImageOps.exif_transpose(imagen).convert("RGBA")
    gris = Image.alpha_composite(Image.new("RGBA", rgba.size, "white"), rgba).convert("L")
    pixeles = np.asarray(gris)
    borde = np.concatenate([pixeles[0], pixeles[-1], pixeles[:, 0], pixeles[:, -1]])
    if np.median(borde) > 127:
        gris = ImageOps.invert(gris)
    if np.ptp(gris) < 40:
        raise ValueError("No se ve ningún dibujo. Usa un trazo oscuro sobre fondo claro y liso.")
    if gris.size == (28, 28):  # Ya tiene el formato de los datos, reencuadrarlo lo emborrona.
        return np.asarray(gris)
    dibujo = encuadrar(ImageOps.autocontrast(gris))
    # Grosor medio del trazo: el doble de su área entre su contorno. El original es de 16 unidades.
    tinta = dibujo.point(lambda v: 255 * (v > 100))
    area = np.count_nonzero(tinta)
    contorno = area - np.count_nonzero(tinta.filter(ImageFilter.MinFilter(3)))
    falta = round(16 - 2 * area / max(1, contorno))
    # shortcut: solo se engrosa, adelgazar si se admiten rotuladores muy gruesos.
    if falta >= 2:
        dibujo = encuadrar(dibujo.filter(ImageFilter.MaxFilter(falta // 2 * 2 + 1)))
    return np.asarray(ImageOps.autocontrast(dibujo.resize((28, 28), Image.Resampling.BOX)))


def predecir(red, archivo):
    with Image.open(archivo, formats=["PNG", "JPEG"]) as imagen:
        if imagen.width * imagen.height > 20_000_000:
            raise ValueError("Usa una imagen de hasta 20 megapíxeles.")
        pixeles = preparar(imagen)
    probabilidades = salidas(red, torch.from_numpy(pixeles.copy())[None]).softmax(dim=1)[0].numpy()
    opciones = [dict(clase=CLASES[i], confianza=float(probabilidades[i]))
                for i in np.argsort(-probabilidades, kind="stable")[:3]]
    return dict(**opciones[0], opciones=opciones, entrada=miniatura(pixeles))


if __name__ == "__main__":
    print(entrenar())
