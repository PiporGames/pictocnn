"""Comprueba que cualquier dibujo llega a la red con el formato de Quick, Draw!: python test_modelo.py"""
import numpy as np
from PIL import Image, ImageDraw

import modelo


def dibujo(tamano, caja, fondo, tinta, ancho, modo="RGB"):
    imagen = Image.new(modo, (tamano, tamano), fondo)
    ImageDraw.Draw(imagen).ellipse(caja, outline=tinta, width=ancho)
    return modelo.preparar(imagen).astype(int)


# El mismo círculo, en el lienzo, pequeño en una esquina, sobre papel y con transparencia.
referencia = dibujo(304, (16, 16, 287, 287), "black", "white", 16)
assert referencia.shape == (28, 28) and referencia.max() == 255 and referencia[14, 14] == 0
for otro in (dibujo(1000, (20, 30, 155, 165), "black", "white", 8),
             dibujo(800, (100, 100, 643, 643), "white", "black", 32),
             dibujo(800, (100, 100, 643, 643), "white", "black", 5),  # Trazo de bolígrafo
             dibujo(800, (100, 100, 643, 643), (0, 0, 0, 0), (0, 0, 0, 255), 32, "RGBA")):
    assert np.abs(otro - referencia).mean() < 8, np.abs(otro - referencia).mean()

try:
    modelo.preparar(Image.new("RGB", (300, 300), "white"))
except ValueError:
    pass
else:
    raise AssertionError("Una imagen vacía debe rechazarse")
print("Correcto")
