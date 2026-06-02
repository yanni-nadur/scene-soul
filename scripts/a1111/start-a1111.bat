@echo off
cd /d "%~dp0"
title Automatic1111 - Character Chat Suite

py -3 "%~dp0..\scripts\disable_quickedit.py" 2>nul

echo.
echo ========================================
echo   Automatic1111 (Stable Diffusion)
echo ========================================
echo.
echo Starting... First launch can take several minutes.
echo Keep this window open. Close it to stop A1111.
echo Do not click inside this window during generation - it can freeze.
echo API only (no browser tab): http://127.0.0.1:7860
echo.
call webui-user.bat
echo.
echo A1111 stopped or exited.
pause
