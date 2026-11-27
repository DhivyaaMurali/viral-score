@echo off
cd /d "%~dp0"

if not exist "venv\Scripts\python.exe" (
    echo Virtual environment not found. Creating venv and installing dependencies...
    python -m venv venv
    if errorlevel 1 (
        echo Failed to create virtual environment. Ensure Python 3.12+ is installed and on PATH.
        pause
        exit /b 1
    )
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 (
        echo Failed to install dependencies from requirements.txt.
        pause
        exit /b 1
    )
)

echo Starting VitalScore at http://127.0.0.1:5000 ...
echo Press Ctrl+C in this window to stop the server.
start "" /b powershell -NoProfile -Command "Start-Sleep -Seconds 2; Start-Process 'http://127.0.0.1:5000'"
"venv\Scripts\python.exe" app.py

if errorlevel 1 (
    echo.
    echo VitalScore exited with an error.
    pause
)
