#!/bin/bash

# Exit on error
set -e

echo "--------------------------------------------------"
echo "Setting up Audio Summarization Pipeline..."
echo "--------------------------------------------------"

# 1. Check for Python
if ! command -v python3 &> /dev/null
then
    echo "Error: python3 could not be found. Please install it."
    exit 1
fi

# 2. Create Virtual Environment
echo "Creating virtual environment (venv)..."
python3 -m venv venv

# 3. Activate and Install Dependencies
echo "Installing dependencies..."
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt

# 4. Check for Ollama
if ! command -v ollama &> /dev/null
then
    echo "--------------------------------------------------"
    echo "NOTE: Ollama is not found in your PATH."
    echo "Please download it from https://ollama.com to run summarization."
    echo "--------------------------------------------------"
else
    echo "Ollama found. Make sure to run 'ollama serve' and 'ollama pull gemma3:1b' before starting."
fi

echo "--------------------------------------------------"
echo "Setup Complete!"
echo "To starting processing audio, run:"
echo "source venv/bin/activate"
echo "python pipeline.py /path/to/your/audio/folder"
echo "--------------------------------------------------"
