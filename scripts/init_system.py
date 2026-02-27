"""Initialize the entire system (Milvus + FalkorDB)."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage.milvus_client import MilvusClient
from src.storage.falkordb_client import FalkorDBClient
from src.utils.logger import app_logger as logger


def main():
    """Initialize both Milvus and FalkorDB."""
    logger.info("=" * 60)
    logger.info("Initializing Legal Research RAG System")
    logger.info("=" * 60)

    # Initialize Milvus
    logger.info("\n1️⃣ Initializing Milvus...")
    try:
        milvus_client = MilvusClient()
        milvus_client.create_collection(drop_existing=True)
        logger.info("✅ Milvus initialized successfully")
        # Don't close - keep connection alive for server mode
    except Exception as e:
        logger.error(f"❌ Milvus initialization failed: {e}")
        sys.exit(1)

    # Initialize FalkorDB
    logger.info("\n2️⃣ Initializing FalkorDB...")
    try:
        graph_client = FalkorDBClient()
        graph_client.initialize_schema()
        logger.info("✅ FalkorDB initialized successfully")
        # Don't close - keep connection alive for server mode
    except Exception as e:
        logger.error(f"❌ FalkorDB initialization failed: {e}")
        sys.exit(1)

    logger.info("\n" + "=" * 60)
    logger.info("✅ System initialization complete!")
    logger.info("=" * 60)
    logger.info("\nNext steps:")
    logger.info("1. Start the FastAPI server: python src/api/main.py")
    logger.info("2. Start the Streamlit UI: streamlit run src/ui/app.py")
    logger.info("3. Upload PDFs and start querying!")


if __name__ == "__main__":
    main()
