@echo off
echo ==========================================
echo 🚀 Starting PrismaManga...
echo ==========================================

:: Check for .venv in root
if exist ".venv" (
    echo Activating .venv...
    call .venv\Scripts\activate
) else (
    if exist "backend\venv" (
        echo Activating backend\venv...
        call backend\venv\Scripts\activate
    ) else (
        echo No virtual environment found. Trying global python...
    )
)

:: Install Dependencies (Verbose)
echo Checking dependencies...
pip install -r requirements.txt

:: Open Browser (non-blocking)
echo Opening http://localhost:8000 ...
start http://localhost:8000

:: Start Server
echo Starting Backend Server...
python -m app.main

pause
