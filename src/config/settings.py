"""Configuration settings for the Legal Research RAG application."""

from pydantic_settings import BaseSettings, SettingsConfigDict
from pathlib import Path
from typing import Optional

# Resolve project root so env file is found regardless of current working directory
PROJECT_ROOT = Path(__file__).resolve().parents[2]


class Settings(BaseSettings):
    """Application settings loaded from environment variables."""

    model_config = SettingsConfigDict(
        env_file=str(PROJECT_ROOT / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore"
    )

    # Google Gemini API
    google_api_key: str

    # Milvus Configuration
    milvus_host: str = "localhost"
    milvus_port: int = 19530
    milvus_uri: str = ""  # Optional URI format (e.g., http://x:19530)
    milvus_token: str = ""  # Optional authentication token
    milvus_db: str = "default"  # Database name
    milvus_collection_name: str = "legal_research_papers"

    # FalkorDB Configuration (Redis-based graph database)
    falkordb_host: str = "localhost"
    falkordb_port: int = 6379
    falkordb_graph_name: str = "legal_research_graph"

    # Redis Configuration
    redis_host: str = "localhost"
    redis_port: int = 6379
    redis_db: int = 0

    # Application Settings
    app_name: str = "Legal Research RAG"
    app_env: str = "development"
    log_level: str = "INFO"

    # File Storage
    data_dir: Path = Path("./data")
    raw_pdf_dir: Path = Path("./data/raw")
    processed_dir: Path = Path("./data/processed")
    cache_dir: Path = Path("./data/cache")

    # Chunking Configuration
    child_chunk_size: int = 512
    child_chunk_overlap: int = 128
    parent_chunk_size_default: int = 2048

    # Embedding Configuration
    embedding_model: str = "gemini-embedding-001"
    embedding_dimension: int = 768

    # LLM Configuration
    llm_model: str = "gemini-2.5-flash"
    llm_temperature: float = 0.1
    llm_max_output_tokens: int = 2048

    # Retrieval Configuration
    top_k_results: int = 10
    hybrid_search_rerank_k: int = 5

    # API Configuration
    api_host: str = "0.0.0.0"
    api_port: int = 8000

    # Streamlit Configuration
    streamlit_port: int = 8501

    # vLLM OCR Configuration
    vllm_api_url: str = "http://localhost:8000/v1/chat/completions"
    vllm_model: str = "deepseek-ai/deepseek-vl2"
    use_vllm_for_scanned_pdfs: bool = True
    scanned_pdf_threshold: float = 0.3  # If less than 30% text, consider as scanned

    def __init__(self, **kwargs):
        super().__init__(**kwargs)
        # Ensure data directories exist
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.raw_pdf_dir.mkdir(parents=True, exist_ok=True)
        self.processed_dir.mkdir(parents=True, exist_ok=True)
        self.cache_dir.mkdir(parents=True, exist_ok=True)


# Global settings instance
settings = Settings()
