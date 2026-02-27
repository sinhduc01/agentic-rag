"""Query API endpoints for RAG operations."""

from fastapi import APIRouter, HTTPException
from src.agent.graph import agent_graph
from src.storage.schemas import QueryRequest, QueryResponse, SearchResult
from src.utils.logger import app_logger as logger

router = APIRouter()


@router.post("/", response_model=QueryResponse)
async def query_documents(request: QueryRequest):
    """
    Query the RAG system.

    This endpoint:
    1. Analyzes the query
    2. Rewrites for better retrieval
    3. Executes hybrid search (vector + graph)
    4. Fuses context
    5. Generates response with LLM
    6. Self-critiques and optionally retrieves more
    7. Returns response with citations
    """
    try:
        logger.info(f"Processing query: {request.query}")

        # Initialize agent state
        initial_state = {
            "query": request.query,
            "rewritten_queries": [],
            "intent": "",
            "entities_mentioned": [],
            "vector_results": [],
            "graph_results": [],
            "fused_context": "",
            "response": "",
            "citations": [],
            "iteration": 0,
            "feedback": "",
            "messages": []
        }

        # Run the agent graph
        final_state = agent_graph.invoke(initial_state)

        # Format response
        search_results = [
            SearchResult(
                id=r["id"],
                text=r["text"],
                score=r.get("child_score", 0.0),
                chunk_type=r["chunk_type"],
                paper_id=r["paper_id"],
                section_name=r["section_name"],
                section_type=r["section_type"],
                parent_id=r.get("parent_id"),
                metadata=r.get("metadata", {})
            )
            for r in final_state.get("vector_results", [])
        ]

        response = QueryResponse(
            query=request.query,
            response=final_state.get("response", "No response generated"),
            sources=search_results,
            graph_context=final_state.get("graph_results", []),
            citations=final_state.get("citations", []),
            metadata={
                "rewritten_queries": final_state.get("rewritten_queries", []),
                "intent": final_state.get("intent", "unknown"),
                "iterations": final_state.get("iteration", 0)
            }
        )

        logger.info(f"Query processed successfully with {len(search_results)} sources")

        return response

    except Exception as e:
        logger.error(f"Query processing failed: {str(e)}")
        raise HTTPException(status_code=500, detail=f"Query failed: {str(e)}")


@router.get("/stats")
async def get_stats():
    """Get system statistics."""
    try:
        from src.storage.milvus_client import MilvusClient
        from src.storage.falkordb_client import FalkorDBClient

        # Don't close connections - they're shared across requests
        milvus_client = MilvusClient()
        graph_client = FalkorDBClient()

        milvus_stats = milvus_client.get_stats()
        graph_stats = graph_client.get_stats()

        # DO NOT close connections here - they use shared connection pools
        # Closing would break other ongoing operations

        return {
            "milvus": milvus_stats,
            "falkordb": graph_stats
        }

    except Exception as e:
        logger.error(f"Failed to get stats: {str(e)}")
        raise HTTPException(status_code=500, detail=str(e))
