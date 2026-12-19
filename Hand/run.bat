@echo off
setlocal
cd /d "%~dp0"
rem Prefer the py launcher with Python 3.11 when available, otherwise use python on PATH.
py -3.11 -c "import mediapipe, PySide6" >nul 2>nul
if not errorlevel 1 (
    py -3.11 main.py
) else (
    python main.py
)
if errorlevel 1 pause
