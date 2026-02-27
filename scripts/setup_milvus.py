"""Initialize Milvus collection for hybrid search."""

import sys
from pathlib import Path

# Add src to path
sys.path.insert(0, str(Path(__file__).parent.parent))

from src.storage.milvus_client import MilvusClient
from src.utils.logger import app_logger as logger


def main():
    """Initialize Milvus collection."""
    logger.info("Initializing Milvus collection...")

    try:
        # Create client
        client = MilvusClient()

        # Create collection (drop existing if any)
        logger.info("Creating collection...")
        client.create_collection(drop_existing=True)

        logger.info("✅ Milvus collection created successfully!")
        logger.info(f"Collection name: {client.collection_name}")
        logger.info("Schema: hybrid search with dense and sparse vectors")

        # Get stats
        stats = client.get_stats()
        logger.info(f"Stats: {stats}")

        # Don't close - keep connection alive for server mode

    except Exception as e:
        logger.error(f"❌ Failed to initialize Milvus: {e}")
        sys.exit(1)


if __name__ == "__main__":
    main()
