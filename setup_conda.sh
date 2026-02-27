#!/bin/bash

# Setup script for conda environment

echo "=================================="
echo "Legal Research RAG - Conda Setup"
echo "=================================="

# Check if conda is available
if ! command -v conda &> /dev/null; then
    echo "❌ Conda not found. Please install Anaconda or Miniconda first."
    exit 1
fi

# Create conda environment if it doesn't exist
if ! conda env list | grep -q "agentic-rag"; then
    echo "Creating conda environment 'agentic-rag'..."
    conda create -n agentic-rag python=3.11 -y
else
    echo "✅ Conda environment 'agentic-rag' already exists"
fi

# Install dependencies
echo "Installing dependencies..."
conda run -n agentic-rag pip install -r requirements.txt

# Create .env file
if [ ! -f .env ]; then
    echo "Creating .env file..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your GOOGLE_API_KEY"
fi

echo ""
echo "=================================="
echo "✅ Conda setup complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Edit .env and add your GOOGLE_API_KEY"
echo "2. Start infrastructure: make start-infra"
echo "3. Initialize databases: make init-db"
echo "4. Run API server: make start-api"
echo "5. Run UI: make start-ui"
