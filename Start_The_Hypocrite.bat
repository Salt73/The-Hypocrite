@echo off
setlocal
title The Hypocrite - Face & Voice Studio
cd /d "%~dp0"

echo =========================================================
echo   THE HYPOCRITE - Face ^& Voice Synthesis Studio
echo   Desktop ^& Mobile Wi-Fi Launcher
echo =========================================================
echo.

where py >nul 2>nul
if %errorlevel%==0 (
    set "PY_CMD=py -3"
) else (
    where python >nul 2>nul
    if %errorlevel%==0 (
        set "PY_CMD=python"
    ) else (
        echo [!] Python 3.10+ was not found on this computer.
        echo Please install Python from https://www.python.org/downloads/ ^(tick "Add python.exe to PATH"^)
        echo then double-click Start_The_Hypocrite.bat again!
        pause
        exit /b 1
    )
)

if not exist "venv\Scripts\python.exe" (
    echo [1/2] Creating The Hypocrite's isolated environment ^(first time only^)...
    %PY_CMD% -m venv venv
    if errorlevel 1 ( pause & exit /b 1 )
)

echo [2/2] Checking required AI ^& media packages ^(requirements.txt^)...
"venv\Scripts\python.exe" -c "import fastapi, uvicorn, cv2, PIL, onnx, onnxruntime, librosa, soundfile, imageio_ffmpeg" >nul 2>nul
if errorlevel 1 (
    echo Installing packages ^(first time only - takes 1-2 minutes^)...
    "venv\Scripts\python.exe" -m pip install --quiet --upgrade pip
    "venv\Scripts\python.exe" -m pip install -r requirements.txt
    if errorlevel 1 ( pause & exit /b 1 )
)

echo.
echo Launching THE HYPOCRITE Studio on http://localhost:8765 ...
echo ^(Keep this window open while using the app on your PC or Phone; close it to stop.^)
start "" "http://localhost:8765"
"venv\Scripts\python.exe" -m uvicorn app:app --host 0.0.0.0 --port 8765
pause
