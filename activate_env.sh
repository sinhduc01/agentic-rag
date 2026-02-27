#!/bin/bash

# Source this file to set up your environment for manual commands
# Usage: source activate_env.sh

export PYTHONPATH=/home/ducts/Project/agentic-rag
echo "✅ PYTHONPATH set to: $PYTHONPATH"

# Activate conda environment
conda activate agentic-rag

echo "✅ Conda environment 'agentic-rag' activated"
echo ""
echo "You can now run commands directly:"
echo "  python src/api/main.py"
echo "  streamlit run src/ui/app.py"
echo "  python scripts/init_system.py"
