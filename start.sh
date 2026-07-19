#!/bin/bash
# Start the Bollywood Song Generator
# Usage: ./start.sh

set -e

echo "🎵 Starting Bollywood Song Generator..."

# Activate conda env
eval "$(conda shell.bash hook)"
conda activate bollywood_pipeline

# Start Ollama in background (if not already running)
if ! curl -s http://localhost:11434/api/tags > /dev/null 2>&1; then
    echo "Starting Ollama..."
    ollama serve &
    sleep 3
fi

echo "✅ Ollama running at http://localhost:11434"

# Launch Gradio UI
echo "🚀 Launching UI at http://127.0.0.1:7860"
cd "$(dirname "$0")"
python app.py
