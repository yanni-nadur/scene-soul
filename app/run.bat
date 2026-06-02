@echo off
cd /d "%~dp0"
title Character Chat

if not exist ".venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3 -m venv .venv 2>nul
    if errorlevel 1 python -m venv .venv
    if errorlevel 1 (
        echo ERROR: Python not found. Install from https://python.org
        pause
        exit /b 1
    )
)

echo Installing dependencies...
".venv\Scripts\python.exe" -m pip install -r requirements.txt -q

".venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:9999/api/health', timeout=2)" 2>nul
if not errorlevel 1 (
    echo.
    echo Server already running on http://127.0.0.1:9999
    start "" "http://127.0.0.1:9999"
    echo Opening browser. Close the OTHER Character Chat window to restart.
    pause
    exit /b 0
)

echo.
echo Starting http://127.0.0.1:9999
echo Keep this window open. Ctrl+C to stop.
echo.

start "" "http://127.0.0.1:9999"
".venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 9999

echo.
if errorlevel 1 echo FAILED - port 9999 in use. Open http://127.0.0.1:9999 or close the other server window.
pause
