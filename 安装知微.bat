@echo off
title ZhiWei AI Installer
cd /d "%~dp0"

rem ---- find a usable Python (launcher first, then PATH) ----
set "PY="
py -3 --version >nul 2>nul && set "PY=py -3"
if not defined PY (
    python --version >nul 2>nul && set "PY=python"
)
if not defined PY (
    python3 --version >nul 2>nul && set "PY=python3"
)

rem ---- no Python at all: silent-install via winget, then re-detect ----
if not defined PY (
    echo [Setup] Python not found. Installing Python 3.12 via winget ...
    winget install -e --id Python.Python.3.12 --silent --accept-package-agreements --accept-source-agreements
    if errorlevel 1 (
        echo [Error] winget install failed. Please install Python manually: https://www.python.org/downloads/
        pause
        exit /b 1
    )
    set "PY="
    py -3 --version >nul 2>nul && set "PY=py -3"
    if not defined PY (
        for /f "delims=" %%i in ('dir /b /ad "%LocalAppData%\Programs\Python" 2^>nul') do (
            if exist "%LocalAppData%\Programs\Python\%%i\python.exe" set "PY=%LocalAppData%\Programs\Python\%%i\python.exe"
        )
    )
    if not defined PY (
        echo [Error] Python installed but not detected. Re-open this file or install manually.
        pause
        exit /b 1
    )
)

echo [Setup] Using Python: %PY%
%PY% -X utf8 install.py "%~dp0"
if errorlevel 1 (
    echo.
    echo [Error] Installation failed. Read the messages above.
    pause
    exit /b 1
)
echo.
echo Done. You can close this window.
ping -n 4 127.0.0.1 >nul
