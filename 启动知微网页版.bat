@echo off
title ZhiWei AI Web
cd /d "%~dp0"
if not exist ".venv\Scripts\python.exe" (
    echo [Setup] No venv found. Running installer first...
    call "安装知微.bat"
)
".venv\Scripts\python.exe" -X utf8 web\server.py
if errorlevel 1 (
    echo.
    echo [Error] Web server exited with an error. Read messages above.
    pause
)
