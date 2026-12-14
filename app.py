from threading import Lock, Thread
import webbrowser

from flask import Flask, render_template, request
from PIL import Image
import modelo

app = Flask(__name__)
app.config.update(MAX_CONTENT_LENGTH=10 * 1024**2, TRUSTED_HOSTS=["127.0.0.1", "localhost"])
bloqueo = Lock()
estado = {"mensaje": "", "paso": 0, "activo": False}
red = None


@app.get("/")
def inicio():
    return render_template("index.html", config=modelo.RECOMENDADO)


@app.get("/estado")
def consultar():
    return dict(estado, disponible=modelo.MODELO.is_file())


def actualizar(mensaje=None, **datos):
    if mensaje is not None:
        datos["mensaje"] = mensaje
    estado.update(datos)


def ejecutar(config):
    global red
    try:
        resultado = modelo.entrenar(actualizar, config)
        red = None  # La siguiente predicción cargará el modelo recién guardado.
        actualizar(resultado, etapa="fin", paso=estado["total"])
    except Exception as error:
        app.logger.exception("Error de entrenamiento")
        actualizar(f"No se pudo entrenar: {error}", etapa="error")
    finally:
        estado["activo"] = False


@app.post("/entrenar")
def entrenar():
    global estado
    # Una petición JSON evita iniciar entrenamientos desde formularios externos.
    if not request.is_json:
        return "", 415
    try:
        config = modelo.configuracion(request.get_json(silent=True))
    except ValueError as error:
        return {"error": str(error)}, 400
    with bloqueo:
        if not estado["activo"]:
            estado = dict(activo=True, mensaje="Iniciando…", etapa="kaggle", paso=0,
                          total=len(config["tasas"])*config["epocas"]+1, config=config, registro=[])
            Thread(target=ejecutar, args=(config,)).start()
    return consultar()


@app.post("/predecir")
def predecir():
    global red
    archivo = request.files.get("imagen")
    if not archivo:
        return {"error": "Selecciona una imagen."}, 400
    with bloqueo:
        if estado["activo"] or not modelo.MODELO.is_file():
            return {"error": "Modelo no disponible."}, 409
        if red is None:
            from tensorflow import keras
            red = keras.models.load_model(modelo.MODELO, compile=False)
        try:
            return modelo.predecir(red, archivo.stream)
        except (ValueError, OSError, Image.DecompressionBombError):
            return {"error": "Usa un PNG o JPEG válido de hasta 20 megapíxeles."}, 400


if __name__ == "__main__":
    webbrowser.open("http://127.0.0.1:5050")
    app.run(port=5050)
