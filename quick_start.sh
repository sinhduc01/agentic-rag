#!/bin/bash

# Quick start script for Legal Research RAG System

echo "=================================="
echo "Legal Research RAG - Quick Start"
echo "=================================="

# Check if .env exists
if [ ! -f .env ]; then
    echo "Creating .env file from template..."
    cp .env.example .env
    echo "⚠️  Please edit .env and add your GOOGLE_API_KEY"
    echo "Then run this script again."
    exit 1
fi

# Check if virtual environment exists
if [ ! -d "venv" ]; then
    echo "Creating virtual environment..."
    python3 -m venv venv
fi

# Activate virtual environment
echo "Activating virtual environment..."
source venv/bin/activate

# Install dependencies
echo "Installing dependencies..."
pip install -q -r requirements.txt

# Start Docker services
echo "Starting Docker services (Milvus, Neo4j, Redis)..."
docker-compose up -d

echo "Waiting for services to be ready (30 seconds)..."
sleep 30

# Initialize databases
echo "Initializing databases..."
python scripts/init_system.py

echo ""
echo "=================================="
echo "✅ Setup complete!"
echo "=================================="
echo ""
echo "Next steps:"
echo "1. Terminal 1: python src/api/main.py"
echo "2. Terminal 2: streamlit run src/ui/app.py"
echo "3. Open browser: http://localhost:8501"
echo ""
echo "Press Ctrl+C to stop"
