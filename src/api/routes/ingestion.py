"""Ingestion API endpoints for processing PDFs."""

import uuid
from pathlib import Path
from fastapi import APIRouter, UploadFile, File, HTTPException
from src.config.settings import settings
from src.ingestion.pdf_converter import PDFConverter
from src.ingestion.chunker import ParentChildChunker
from src.ingestion.entity_extractor import EntityExtractor
from src.storage.milvus_client import MilvusClient
from src.storage.falkordb_client import FalkorDBClient
from src.storage.schemas import IngestionResponse
from src.utils.logger import app_logger as logger

router = APIRouter()

# Initialize components
pdf_converter = PDFConverter()
chunker = ParentChildChunker()
entity_extractor = EntityExtractor()


@router.post("/", response_model=IngestionResponse)
async def ingest_pdf(file: UploadFile = File(...)):
    """
    Upload and process a PDF document.

    This endpoint:
    1. Converts PDF to markdown
    2. Creates parent-child chunks
    3. Extracts legal entities
    4. Indexes in Milvus (vector search)
    5. Creates knowledge graph in FalkorDB (graph search)
    """
    try:
        logger.info(f"Starting ingestion for: {file.filename}")

        # Save uploaded file
        paper_id = str(uuid.uuid4())
        pdf_path = settings.raw_pdf_dir / f"{paper_id}_{file.filename}"

        with open(pdf_path, "wb") as f:
            content = await file.read()
            f.write(content)

        logger.info(f"Saved PDF to {pdf_path}")

        # Step 1: Convert PDF to markdown
        conversion_result = pdf_converter.convert(pdf_path)

        # Step 2: Create chunks
        chunks_data = chunker.chunk_document(
            markdown=conversion_result["markdown"],
            structure=conversion_result["structure"],
            paper_id=paper_id
        )

        # Step 3: Extract entities from parent chunks
        entities_by_chunk = entity_extractor.extract_batch(chunks_data["parents"])

        all_entities = []
        for chunk_entities in entities_by_chunk.values():
            all_entities.extend(chunk_entities)

        # Deduplicate entities
        deduplicated_entities = entity_extractor.deduplicate_entities(all_entities)

        logger.info(f"Extracted {len(deduplicated_entities)} unique entities")

        # Step 4: Index in Milvus
        milvus_client = MilvusClient()

        # Ensure collection exists
        if not milvus_client.collection:
            milvus_client.create_collection()

        # Insert both parent and child chunks
        all_chunks = chunks_data["parents"] + chunks_data["children"]
        milvus_client.insert_chunks(all_chunks, fit_bm25=True)

        logger.info(f"Indexed {len(all_chunks)} chunks in Milvus")

        # Step 5: Create knowledge graph in FalkorDB
        graph_client = FalkorDBClient()

        # Create paper node
        paper_metadata = {
            "id": paper_id,
            "title": conversion_result["metadata"]["title"],
            "authors": conversion_result["metadata"]["authors"],
            "year": conversion_result["metadata"].get("year"),
            "doi": conversion_result["metadata"].get("doi"),
            "filename": file.filename
        }

        graph_client.create_paper_node(paper_metadata)

        # Create section nodes
        for parent_chunk in chunks_data["parents"]:
            section_data = {
                "id": parent_chunk["id"],
                "paper_id": paper_id,
                "name": parent_chunk["section_name"],
                "type": parent_chunk["section_type"],
                "level": parent_chunk["metadata"].get("section_level", 1),
                "milvus_chunk_ids": [parent_chunk["id"]],
                "milvus_parent_id": parent_chunk["id"]
            }
            graph_client.create_section_node(section_data, paper_id)

        # Create entity nodes
        for idx, entity in enumerate(deduplicated_entities):
            entity_id = f"{paper_id}_entity_{idx}"
            entity_data = {
                "id": entity_id,
                "name": entity["name"],
                "type": entity["type"],
                "description": entity["description"],
                "confidence": entity["confidence"],
                "metadata": entity.get("metadata", {})
            }

            graph_client.create_entity_node(entity_data)

            # Link entity to section
            source_chunk = entity.get("source_chunk_id")
            if source_chunk:
                graph_client.link_entity_to_section(entity_id, source_chunk, source_chunk)

        logger.info(f"Created knowledge graph with {len(deduplicated_entities)} entities")

        # DO NOT close connections - they use shared connection pools
        # Closing would break subsequent operations

        return IngestionResponse(
            paper_id=paper_id,
            filename=file.filename,
            num_chunks=len(all_chunks),
            num_entities=len(deduplicated_entities),
            status="success",
            message=f"Successfully ingested {file.filename}"
        )

    except Exception as e:
        logger.error(f"Ingestion failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Ingestion failed: {str(e)}")


@router.get("/status/{paper_id}")
async def get_ingestion_status(paper_id: str):
    """Get ingestion status for a paper."""
    try:
        graph_client = FalkorDBClient()
        paper_data = graph_client.query_by_paper(paper_id)

        # DO NOT close connection - shared connection pool

        if not paper_data:
            raise HTTPException(status_code=404, detail="Paper not found")

        return {
            "paper_id": paper_id,
            "metadata": paper_data["paper"],
            "num_sections": len(paper_data["sections"]),
            "num_entities": len(paper_data["entities"])
        }

    except HTTPException:
        raise
    except Exception as e:
        logger.error(f"Failed to get status: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
