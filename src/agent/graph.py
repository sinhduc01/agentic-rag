"""LangGraph workflow definition for Legal Research RAG."""

from langgraph.graph import StateGraph, END
from src.agent.state import AgentState
from src.agent.nodes import (
    query_analyzer,
    query_rewriter,
    hybrid_retriever_node,
    context_fusion,
    response_generator,
    self_critique,
    should_retrieve_more
)
from src.utils.logger import app_logger as logger


def create_agent_graph():
    """
    Create the LangGraph workflow for legal research RAG.

    Workflow:
        1. Analyze query intent
        2. Rewrite query for better retrieval
        3. Execute hybrid retrieval (vector + graph)
        4. Fuse context from both sources
        5. Generate response
        6. Self-critique (optionally retrieve more)
        7. Return final response
    """
    logger.info("Creating LangGraph agent workflow")

    # Initialize graph
    workflow = StateGraph(AgentState)

    # Add nodes
    workflow.add_node("analyze", query_analyzer)
    workflow.add_node("rewrite", query_rewriter)
    workflow.add_node("retrieve", hybrid_retriever_node)
    workflow.add_node("fuse", context_fusion)
    workflow.add_node("generate", response_generator)
    workflow.add_node("critique", self_critique)

    # Define edges
    workflow.set_entry_point("analyze")
    workflow.add_edge("analyze", "rewrite")
    workflow.add_edge("rewrite", "retrieve")
    workflow.add_edge("retrieve", "fuse")
    workflow.add_edge("fuse", "generate")
    workflow.add_edge("generate", "critique")

    # Conditional edge from critique
    workflow.add_conditional_edges(
        "critique",
        should_retrieve_more,
        {
            "retrieve_more": "rewrite",  # Go back to rewrite and retry
            "finish": END
        }
    )

    # Compile graph
    graph = workflow.compile()

    logger.info("LangGraph agent workflow created")

    return graph


# Create singleton instance
agent_graph = create_agent_graph()
