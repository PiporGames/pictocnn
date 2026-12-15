"""Mide en validación qué aporta cada mejora de la red: python comparar.py (no usa el test)"""
import json

import numpy as np
import torch
from torch import nn

import modelo

VALIDACION = 2_000  # Dibujos por categoría
disp = modelo.dispositivo()
for mensaje in modelo.fuentes():
    print(mensaje)
x, y = modelo.cargar("desarrollo")
x, y = (torch.from_numpy(d).to(disp).unflatten(0, (len(modelo.CLASES), -1)) for d in (x, y))
x_val, y_val = x[:, :VALIDACION].flatten(0, 1), y[:, :VALIDACION].flatten()


def mlp():
    return nn.Sequential(nn.Flatten(), nn.Linear(784, 128), nn.ReLU(), nn.Dropout(.3), nn.Linear(128, 10))


def cnn(filtros, normalizar, densa):
    capas, entrada = [nn.Unflatten(1, (1, 28))], 1
    for f in filtros:
        capas += [nn.Conv2d(entrada, f, 3, padding=1), *[nn.BatchNorm2d(f)] * normalizar, nn.ReLU(), nn.MaxPool2d(2)]
        entrada = f
    lado = 28 // 2**len(filtros)
    return nn.Sequential(*capas, nn.Flatten(), nn.Linear(entrada * lado**2, densa), nn.ReLU(),
                         nn.Dropout(.3), nn.Linear(densa, 10))


def ajustar(crear, por_clase, reflejar):
    torch.manual_seed(42)
    red = crear().to(disp)
    x_tr = x[:, VALIDACION:VALIDACION+por_clase].flatten(0, 1)
    y_tr = y[:, VALIDACION:VALIDACION+por_clase].flatten()
    optimizador, perdida = torch.optim.Adam(red.parameters(), lr=.001), nn.CrossEntropyLoss()
    mejor, espera = (np.inf, 0), 0
    for _ in range(10):
        red.train()
        for i in torch.randperm(len(x_tr), device=disp).split(128):
            lote = x_tr[i]
            if reflejar:
                lote = torch.where(torch.rand(len(i), 1, 1, device=disp) < .5, lote.flip(2), lote)
            optimizador.zero_grad()
            perdida(red(lote / 127.5 - 1), y_tr[i]).backward()
            optimizador.step()
        logits = modelo.salidas(red, x_val / 127.5 - 1)
        medida = perdida(logits, y_val).item(), (logits.argmax(1) == y_val).float().mean().item()
        espera = 0 if medida[0] < mejor[0] else espera + 1
        mejor = min(mejor, medida)
        if espera == 2:
            break
    return dict(perdida=mejor[0], exactitud=mejor[1], parametros=sum(p.numel() for p in red.parameters()))


resultados = {}
for nombre, *opciones in [
    ("MLP", mlp, 8_000, False),
    ("CNN de 2 bloques", lambda: cnn((32, 64), False, 64), 8_000, False),
    ("Más datos", lambda: cnn((32, 64), False, 64), 18_000, False),
    ("Normalización y reflejo", lambda: cnn((32, 64), True, 128), 18_000, True),
    ("Tercer bloque", lambda: cnn((32, 64, 128), True, 128), 18_000, True),
]:
    resultados[nombre] = r = ajustar(*opciones)
    print(f"{nombre:24} {r['exactitud']:.2%} · pérdida {r['perdida']:.4f} · {r['parametros']:,} parámetros")
modelo.RESULTADOS.mkdir(parents=True, exist_ok=True)
(modelo.RESULTADOS / "comparacion.json").write_text(json.dumps(resultados, indent=2, ensure_ascii=False), encoding="utf8")
