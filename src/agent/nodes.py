"""Agent nodes for the LangGraph workflow."""

import json
from typing import Dict
from langchain_google_genai import ChatGoogleGenerativeAI
from src.agent.state import AgentState
from src.retrieval.hybrid_search import HybridRetriever
from src.config.settings import settings
from src.config.prompts import (
    LEGAL_QUERY_REWRITE_PROMPT,
    LEGAL_RESPONSE_GENERATION_PROMPT,
    LEGAL_SELF_CRITIQUE_PROMPT,
    QUERY_ANALYSIS_PROMPT
)
from src.utils.logger import app_logger as logger


# Initialize LLM
llm = ChatGoogleGenerativeAI(
    model=settings.llm_model,
    google_api_key=settings.google_api_key,
    temperature=settings.llm_temperature,
    max_output_tokens=settings.llm_max_output_tokens
)

# Initialize retriever
retriever = HybridRetriever()


def query_analyzer(state: AgentState) -> AgentState:
    """Analyze the query and determine search strategy."""
    query = state["query"]

    logger.info(f"Analyzing query: {query}")

    prompt = QUERY_ANALYSIS_PROMPT.format(query=query)
    response = llm.invoke(prompt)

    try:
        analysis = json.loads(response.content)
        state["intent"] = analysis.get("intent", "factual")
        state["entities_mentioned"] = analysis.get("entities", [])
        logger.info(f"Query intent: {state['intent']}")
    except:
        state["intent"] = "factual"
        state["entities_mentioned"] = []

    return state


def query_rewriter(state: AgentState) -> AgentState:
    """Rewrite query for better retrieval."""
    query = state["query"]

    logger.info("Rewriting query")

    prompt = LEGAL_QUERY_REWRITE_PROMPT.format(query=query)
    response = llm.invoke(prompt)

    try:
        rewritten = json.loads(response.content)
        if isinstance(rewritten, list):
            state["rewritten_queries"] = rewritten
        else:
            state["rewritten_queries"] = [query]
    except:
        state["rewritten_queries"] = [query]

    logger.info(f"Rewritten to {len(state['rewritten_queries'])} queries")
    return state


def hybrid_retriever_node(state: AgentState) -> AgentState:
    """Execute hybrid retrieval."""
    queries = state.get("rewritten_queries", [state["query"]])

    logger.info("Performing hybrid retrieval")

    all_results = {
        "vector_results": [],
        "graph_results": []
    }

    # Retrieve for each rewritten query
    for query in queries[:2]:  # Limit to 2 queries to avoid overload
        results = retriever.retrieve(
            query=query,
            top_k=5,
            use_vector=True,
            use_graph=True
        )

        all_results["vector_results"].extend(results["vector_results"])
        all_results["graph_results"].extend(results["graph_results"])

    # Deduplicate results
    seen_ids = set()
    unique_vector = []
    for r in all_results["vector_results"]:
        if r["id"] not in seen_ids:
            seen_ids.add(r["id"])
            unique_vector.append(r)

    state["vector_results"] = unique_vector[:10]  # Top 10
    state["graph_results"] = all_results["graph_results"][:10]

    logger.info(f"Retrieved {len(state['vector_results'])} vector results, {len(state['graph_results'])} graph results")

    return state


def context_fusion(state: AgentState) -> AgentState:
    """Fuse vector and graph results into coherent context."""
    vector_results = state.get("vector_results", [])
    graph_results = state.get("graph_results", [])

    logger.info("Fusing context")

    # Format vector context
    vector_context = "\n\n".join([
        f"[Source: {r['paper_id']}, Section: {r['section_name']}]\n{r['text']}"
        for r in vector_results
    ])

    # Format graph context
    graph_context = "\n\n".join([
        f"Entity: {g.get('name', 'Unknown')} (Type: {g.get('type', 'Unknown')})\n"
        f"Description: {g.get('description', 'N/A')}\n"
        f"Related: {len(g.get('connections', []))} connections"
        for g in graph_results
    ])

    # Combine
    fused = f"## Retrieved Text Passages:\n{vector_context}\n\n## Related Legal Entities:\n{graph_context}"

    state["fused_context"] = fused

    return state


def response_generator(state: AgentState) -> AgentState:
    """Generate response from context."""
    query = state["query"]
    context = state.get("fused_context", "")

    logger.info("Generating response")

    prompt = LEGAL_RESPONSE_GENERATION_PROMPT.format(
        query=query,
        context=context
    )

    response = llm.invoke(prompt)
    state["response"] = response.content

    # Extract citations (simple version)
    citations = []
    for result in state.get("vector_results", []):
        citations.append({
            "paper_id": result["paper_id"],
            "section": result["section_name"],
            "text_preview": result["text"][:150] + "..."
        })

    state["citations"] = citations
    state["iteration"] = state.get("iteration", 0) + 1

    logger.info("Response generated")

    return state


def self_critique(state: AgentState) -> AgentState:
    """Validate response quality."""
    query = state["query"]
    response = state.get("response", "")
    context = state.get("fused_context", "")

    logger.info("Performing self-critique")

    prompt = LEGAL_SELF_CRITIQUE_PROMPT.format(
        query=query,
        response=response,
        context=context[:2000]  # Limit context to avoid token overflow
    )

    critique = llm.invoke(prompt)

    state["feedback"] = critique.content

    logger.info(f"Critique: {critique.content[:100]}")

    return state


def should_retrieve_more(state: AgentState) -> str:
    """Decide whether to retrieve more context or finish."""
    iteration = state.get("iteration", 0)
    feedback = state.get("feedback", "").lower()

    # Max 2 iterations
    if iteration >= 2:
        return "finish"

    # Check if insufficient
    if "insufficient" in feedback:
        logger.info("Retrieving more context")
        return "retrieve_more"

    return "finish"
