"""LangGraph state definition for the RAG agent."""

from typing import TypedDict, List, Dict, Annotated
from langgraph.graph.message import add_messages


class AgentState(TypedDict):
    """State for the Legal Research RAG agent."""

    # Input
    query: str

    # Query processing
    rewritten_queries: List[str]
    intent: str
    entities_mentioned: List[str]

    # Retrieval
    vector_results: List[Dict]
    graph_results: List[Dict]

    # Context
    fused_context: str

    # Generation
    response: str
    citations: List[Dict]

    # Control flow
    iteration: int
    feedback: str
    messages: Annotated[List, add_messages]
