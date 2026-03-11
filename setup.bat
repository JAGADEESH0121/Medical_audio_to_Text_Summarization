@echo off
setlocal

echo --------------------------------------------------
echo Setting up Audio Summarization Pipeline (Windows)
echo --------------------------------------------------

:: 1. Check for Python
python --version >nul 2>&1
if %errorlevel% neq 0 (
    echo Error: python could not be found. Please install Python 3.10+ and add it to your PATH.
    pause
    exit /b 1
)

:: 2. Create Virtual Environment
echo Creating virtual environment (venv)...
python -m venv venv

:: 3. Activate and Install Dependencies
echo Installing dependencies...
call venv\Scripts\activate
python -m pip install --upgrade pip
pip install -r requirements.txt

:: 4. Check for Ollama
where ollama >nul 2>&1
if %errorlevel% neq 0 (
    echo --------------------------------------------------
    echo NOTE: Ollama is not found in your PATH.
    echo Please download it from https://ollama.com to run summarization.
    echo --------------------------------------------------
) else (
    echo Ollama found. Make sure to run 'ollama serve' and 'ollama pull gemma3:1b' before starting.
)

echo --------------------------------------------------
echo Setup Complete!
echo To starting processing audio, run:
echo call venv\Scripts\activate
echo python pipeline.py C:\path\to\your\audio\folder
echo --------------------------------------------------
pause
