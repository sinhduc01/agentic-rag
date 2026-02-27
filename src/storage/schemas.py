"""Pydantic models for data validation and serialization."""

from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field
from datetime import datetime


class PaperMetadata(BaseModel):
    """Metadata for a legal research paper."""

    title: str
    authors: List[str] = []
    year: Optional[int] = None
    doi: Optional[str] = None
    filename: str
    num_pages: int = 0
    source: Optional[str] = None


class ChunkMetadata(BaseModel):
    """Metadata for a document chunk."""

    section_level: int = 1
    page: Optional[int] = None
    token_count: int = 0
    graph_section_id: Optional[str] = None
    graph_entity_ids: List[str] = []


class Chunk(BaseModel):
    """Document chunk (parent or child)."""

    id: str
    paper_id: str
    chunk_type: str  # "parent" or "child"
    text: str
    section_name: str
    section_type: str
    parent_id: Optional[str] = None
    chunk_index: int = 0
    metadata: ChunkMetadata = Field(default_factory=ChunkMetadata)


class SearchResult(BaseModel):
    """Search result from vector or graph query."""

    id: str
    text: str
    score: float
    chunk_type: str
    paper_id: str
    section_name: str
    section_type: str
    parent_id: Optional[str] = None
    metadata: Dict[str, Any] = {}


class EntityData(BaseModel):
    """Legal entity extracted from text."""

    id: str
    name: str
    type: str
    description: str
    confidence: float = Field(ge=0.0, le=1.0)
    context: str
    source_chunk_id: Optional[str] = None
    source_section: Optional[str] = None
    metadata: Dict[str, Any] = {}


class RelationshipData(BaseModel):
    """Relationship between entities."""

    source: str
    source_type: str
    target: str
    target_type: str
    relationship: str
    context: Optional[str] = None


class QueryRequest(BaseModel):
    """Request for RAG query."""

    query: str
    top_k: int = Field(default=10, ge=1, le=50)
    filter_paper_id: Optional[str] = None
    use_graph: bool = True
    use_vector: bool = True


class QueryResponse(BaseModel):
    """Response from RAG query."""

    query: str
    response: str
    sources: List[SearchResult]
    graph_context: List[Dict] = []
    citations: List[Dict] = []
    metadata: Dict[str, Any] = {}


class IngestionRequest(BaseModel):
    """Request to ingest a document."""

    filename: str
    extract_entities: bool = True
    create_graph: bool = True


class IngestionResponse(BaseModel):
    """Response from document ingestion."""

    paper_id: str
    filename: str
    num_chunks: int
    num_entities: int
    status: str
    message: Optional[str] = None


class PaperInfo(BaseModel):
    """Information about an ingested paper."""

    paper_id: str
    metadata: PaperMetadata
    num_chunks: int
    num_entities: int
    sections: List[str]
    ingested_at: datetime = Field(default_factory=datetime.now)
