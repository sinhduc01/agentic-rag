.PHONY: help setup start-infra stop-infra init-db start-api start-ui clean test

help:
	@echo "Legal Research RAG - Makefile Commands"
	@echo "======================================"
	@echo ""
	@echo "🚀 Commands:"
	@echo "  make setup        - Install dependencies (requires Python venv activated)"
	@echo "  make start-infra  - Start Docker services (FalkorDB)"
	@echo "  make stop-infra   - Stop Docker services"
	@echo "  make init-db      - Initialize Milvus and FalkorDB"
	@echo "  make start-api    - Start FastAPI server"
	@echo "  make start-ui     - Start Streamlit UI"
	@echo "  make run          - Full setup and run"
	@echo "  make clean        - Clean up data and containers"
	@echo "  make test         - Run tests"
	@echo ""
	@echo "💡 Note: Activate your Python virtual environment first!"

setup:
	@echo "Setting up environment..."
	@cp -n .env.example .env || true
	@echo "Installing dependencies..."
	@pip install -r requirements.txt || echo "⚠️  Make sure your virtual environment is activated"
	@echo "✅ Setup complete. Edit .env to add your GOOGLE_API_KEY"

start-infra:
	@echo "Starting infrastructure..."
	@docker compose up -d
	@echo "Waiting for services..."
	@sleep 10
	@echo "✅ Infrastructure running"

stop-infra:
	@echo "Stopping infrastructure..."
	@docker compose down
	@echo "✅ Infrastructure stopped"

init-db:
	@echo "Initializing databases..."
	@cd /home/ducts/Project/agentic-rag && PYTHONPATH=/home/ducts/Project/agentic-rag python scripts/init_system.py
	@echo "✅ Databases initialized"

start-api:
	@echo "Starting FastAPI server..."
	@cd /home/ducts/Project/agentic-rag && PYTHONPATH=/home/ducts/Project/agentic-rag python src/api/main.py

start-ui:
	@echo "Starting Streamlit UI..."
	@cd /home/ducts/Project/agentic-rag && PYTHONPATH=/home/ducts/Project/agentic-rag streamlit run src/ui/app.py

run: setup start-infra init-db
	@echo "======================================"
	@echo "✅ System ready!"
	@echo "======================================"
	@echo "Run in separate terminals:"
	@echo "  make start-api"
	@echo "  make start-ui"

clean:
	@echo "Cleaning up..."
	@docker compose down -v
	@rm -rf data/milvus/* data/falkordb/*
	@rm -rf data/raw/* data/processed/* data/cache/*
	@echo "✅ Cleaned"

test:
	@cd /home/ducts/Project/agentic-rag && PYTHONPATH=/home/ducts/Project/agentic-rag pytest tests/ -v
