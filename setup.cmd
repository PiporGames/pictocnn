@echo off
cd /d "%~dp0"
py -3.13 -m venv .venv && ".venv\Scripts\python.exe" -m pip install -r requirements.txt && echo Listo. Abre iniciar.cmd
if errorlevel 1 echo No se pudo instalar. Comprueba que tienes Python 3.13 y conexion a internet.
pause
