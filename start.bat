@echo off
cd /d "%~dp0"
set APP_DIR=%~dp0app
title Character Chat Suite

REM Stop Windows from pausing this window when you click it (Quick Edit Mode).
py -3 "%~dp0scripts\disable_quickedit.py" 2>nul
if exist "%APP_DIR%\.venv\Scripts\python.exe" (
    "%APP_DIR%\.venv\Scripts\python.exe" "%~dp0scripts\disable_quickedit.py" 2>nul
)
set SD_DIR=%~dp0sd-webui
set SD_ORIG=d:\Personal\Programas\stable-diffusion-webui
set APP_URL=http://127.0.0.1:9999
set SD_URL=http://127.0.0.1:7860

echo.
echo ========================================
echo   Character Chat Suite
echo ========================================
echo.

if not exist "%APP_DIR%\.venv\Scripts\python.exe" (
    echo Creating virtual environment...
    py -3 -m venv "%APP_DIR%\.venv" 2>nul || python -m venv "%APP_DIR%\.venv"
    if errorlevel 1 (
        echo ERROR: Python not found. Install from https://python.org
        pause
        exit /b 1
    )
)

echo Installing app dependencies...
"%APP_DIR%\.venv\Scripts\python.exe" -m pip install -r "%APP_DIR%\requirements.txt" -q
if errorlevel 1 (
    echo ERROR: pip install failed.
    pause
    exit /b 1
)

echo Checking Ollama...
"%APP_DIR%\.venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:11434/api/tags', timeout=3)" 2>nul
if errorlevel 1 (
    echo WARNING: Ollama not reachable at http://127.0.0.1:11434 - start Ollama first.
) else (
    "%APP_DIR%\.venv\Scripts\python.exe" "%~dp0scripts\ensure_ollama_model.py"
)

echo Checking Stable Diffusion API...
"%APP_DIR%\.venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('%SD_URL%/sdapi/v1/samplers', timeout=3)" 2>nul
if errorlevel 1 (
    echo.
    echo A1111 not running. Starting Stable Diffusion API in a new window...
    echo No browser tab for SD - only Character Chat opens in your browser.
    echo Watch the A1111 window for load progress - first start can take several minutes.
    echo.
    if not exist "%SD_DIR%\venv\Scripts\python.exe" (
        if exist "%SD_ORIG%\venv\Scripts\python.exe" (
            echo Linking venv to your original A1111 install...
            if exist "%SD_DIR%\venv" rmdir /s /q "%SD_DIR%\venv" 2>nul
            mklink /J "%SD_DIR%\venv" "%SD_ORIG%\venv"
        )
    )
    start "A1111" /D "%SD_DIR%" cmd /k call start-a1111.bat
    echo Waiting for A1111 API up to 5 minutes...
    "%APP_DIR%\.venv\Scripts\python.exe" "%~dp0scripts\wait_for_sd.py" "%SD_URL%" 300
    if errorlevel 1 (
        echo.
        echo ERROR: A1111 did not become ready.
        echo Check the "A1111" window for errors, or run: sd-webui\start-a1111.bat
        pause
        exit /b 1
    )
) else (
    echo A1111 already running.
)

"%APP_DIR%\.venv\Scripts\python.exe" -c "import urllib.request; urllib.request.urlopen('%APP_URL%/api/health', timeout=2)" 2>nul
if not errorlevel 1 (
    echo.
    echo Server already running at %APP_URL%
    start "" "%APP_URL%"
    pause
    exit /b 0
)

echo.
echo Starting Character Chat at %APP_URL%
echo Keep THIS window open. Ctrl+C to stop the chat server.
echo Do not click inside this window while generating images - it can freeze the app.
echo.

start "" "%APP_URL%"
cd /d "%APP_DIR%"
"%APP_DIR%\.venv\Scripts\python.exe" -m uvicorn backend.main:app --host 127.0.0.1 --port 9999

echo.
if errorlevel 1 echo FAILED - port 9999 may be in use. Close other servers first.
pause
