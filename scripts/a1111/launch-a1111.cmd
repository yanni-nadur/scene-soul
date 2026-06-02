@echo off
cd /d "%~dp0"
if exist "%~dp0..\app\.venv\Scripts\python.exe" (
    "%~dp0..\app\.venv\Scripts\python.exe" "%~dp0..\scripts\disable_quickedit.py" 2>nul
)
call start-a1111.bat
