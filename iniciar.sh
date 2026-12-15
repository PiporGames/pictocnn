#!/bin/sh
cd "$(dirname "$0")" || exit 1
.venv/bin/python app.py || { printf 'Pulsa Intro para cerrar… '; read -r _; }
