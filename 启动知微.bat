@echo off
title ZhiWei AI - Local LLM
cd /d "%~dp0"

set "PY=%~dp0.venv\Scripts\python.exe"

if exist "%PY%" goto run

echo [Setup] First run: creating Python environment, please wait a few minutes...
py -3 -m venv .venv
if errorlevel 1 python -m venv .venv
"%PY%" -m pip install --upgrade pip -i https://pypi.tuna.tsinghua.edu.cn/simple
"%PY%" -m pip install torch --index-url https://download.pytorch.org/whl/cpu
"%PY%" -m pip install PySide6 numpy -i https://pypi.tuna.tsinghua.edu.cn/simple
echo [Setup] Done.

:run
set PYTHONUNBUFFERED=1
set KMP_DUPLICATE_LIB_OK=TRUE
"%PY%" -X utf8 main.py
if errorlevel 1 (
    echo.
    echo [Error] Startup failed. Please copy the message above, or run manually:
    echo     .venv\Scripts\python.exe -X utf8 main.py
    pause
)
