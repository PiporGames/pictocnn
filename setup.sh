#!/bin/sh
cd "$(dirname "$0")" || exit 1
python=$(command -v python3.13 || command -v python3)
if "$python" -m venv .venv && .venv/bin/python -m pip install -r requirements.txt; then
    echo 'Listo. Ejecuta ./iniciar.sh'
else
    echo 'No se pudo instalar. Comprueba que tienes Python 3.13, su paquete venv y conexión a internet.'
    exit 1
fi
