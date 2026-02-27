"""Hybrid search retrieval combining vector and graph queries."""

from typing import List, Dict
from src.storage.milvus_client import MilvusClient
from src.storage.falkordb_client import FalkorDBClient
from src.storage.schemas import SearchResult
from src.utils.logger import app_logger as logger


class HybridRetriever:
    """Combines vector search (Milvus) and graph queries (FalkorDB) for retrieval."""

    def __init__(self, milvus_client: MilvusClient = None, graph_client: FalkorDBClient = None):
        """
        Initialize hybrid retriever.

        Args:
            milvus_client: Milvus client instance
            graph_client: FalkorDB graph client instance
        """
        self.milvus_client = milvus_client or MilvusClient()
        self.graph_client = graph_client or FalkorDBClient()

        logger.info("HybridRetriever initialized")

    def retrieve(
        self,
        query: str,
        top_k: int = 10,
        use_vector: bool = True,
        use_graph: bool = True,
        filter_expr: str = None
    ) -> Dict:
        """
        Perform hybrid retrieval combining vector and graph search.

        Args:
            query: Search query
            top_k: Number of results
            use_vector: Whether to use vector search
            use_graph: Whether to use graph queries
            filter_expr: Optional Milvus filter expression

        Returns:
            Dictionary with vector_results and graph_results
        """
        results = {
            "vector_results": [],
            "graph_results": [],
            "query": query
        }

        # Vector search
        if use_vector:
            vector_results = self.milvus_client.hybrid_search(
                query=query,
                limit=top_k,
                rerank_k=top_k,
                filter_expr=filter_expr
            )

            # Get parent chunks for child results
            parent_results = self._get_parent_chunks(vector_results)
            results["vector_results"] = parent_results

            logger.info(f"Vector search returned {len(parent_results)} results")

        # Graph search
        if use_graph:
            graph_results = self._graph_query(query, top_k)
            results["graph_results"] = graph_results

            logger.info(f"Graph search returned {len(graph_results)} results")

        return results

    def _get_parent_chunks(self, child_results: List[Dict]) -> List[Dict]:
        """
        Retrieve parent chunks for child search results.

        Args:
            child_results: List of child chunk search results

        Returns:
            List of parent chunks with enhanced metadata
        """
        parent_ids = []

        for result in child_results:
            parent_id = result.get("parent_id")
            if parent_id and parent_id not in parent_ids:
                parent_ids.append(parent_id)

        if not parent_ids:
            return child_results

        # Retrieve parent chunks
        parents = self.milvus_client.get_parent_chunks(parent_ids)

        # Match parents to child scores
        parent_dict = {p["id"]: p for p in parents}
        parent_results = []

        for child in child_results:
            parent_id = child.get("parent_id")
            if parent_id and parent_id in parent_dict:
                parent = parent_dict[parent_id].copy()
                parent["child_score"] = child["score"]
                parent["child_text"] = child["text"]
                parent_results.append(parent)
            else:
                # No parent, use child directly
                parent_results.append(child)

        # Deduplicate parents
        seen = set()
        unique_parents = []
        for p in parent_results:
            if p["id"] not in seen:
                seen.add(p["id"])
                unique_parents.append(p)

        return unique_parents

    def _graph_query(self, query: str, limit: int = 10) -> List[Dict]:
        """
        Query knowledge graph for related entities.

        Args:
            query: Search query
            limit: Maximum number of results

        Returns:
            List of entity matches with relationships
        """
        # Extract potential entity names from query (simple keyword extraction)
        keywords = self._extract_keywords(query)

        all_entities = []

        for keyword in keywords[:3]:  # Limit to top 3 keywords
            entities = self.graph_client.find_related_entities(
                entity_name=keyword,
                limit=10
            )
            all_entities.extend(entities)

        # Deduplicate and limit
        seen_ids = set()
        unique_entities = []

        for entity in all_entities:
            entity_id = entity.get("id")
            if entity_id and entity_id not in seen_ids:
                seen_ids.add(entity_id)
                unique_entities.append(entity)

            if len(unique_entities) >= limit:
                break

        return unique_entities

    def _extract_keywords(self, query: str) -> List[str]:
        """
        Extract keywords from query for graph search using LLM.

        Args:
            query: Search query

        Returns:
            List of keywords and entity names
        """
        from langchain_google_genai import ChatGoogleGenerativeAI
        from src.config.settings import settings

        try:
            # Use Gemini to extract meaningful entities/keywords
            llm = ChatGoogleGenerativeAI(
                model="gemini-2.5-flash",
                google_api_key=settings.google_api_key,
                temperature=0
            )

            prompt = f"""Extract key entities, names, and important terms from this query.
Focus on:
- Organizations (e.g., "National Assembly", "Quốc hội")
- Legal terms (e.g., "statute", "luật")
- Proper nouns
- Multi-word concepts

Query: {query}

Return ONLY a comma-separated list of the key terms, preserving multi-word phrases.
Example: "Quốc hội, văn bản pháp luật"
"""

            response = llm.invoke(prompt)
            keywords_text = response.content.strip()

            # Split by comma and clean
            keywords = [k.strip() for k in keywords_text.split(',') if k.strip()]

            logger.info(f"Extracted keywords from query '{query}': {keywords}")

            # Fallback to simple extraction if LLM returns nothing useful
            if not keywords:
                # Fallback: extract longer phrases (2+ words) and individual words > 3 chars
                words = query.split()
                keywords = []

                # Try to capture 2-word phrases first
                for i in range(len(words) - 1):
                    phrase = f"{words[i]} {words[i+1]}"
                    if len(phrase) > 5:  # Meaningful phrases
                        keywords.append(phrase)

                # Add individual words > 3 chars
                keywords.extend([w.strip("?.,!") for w in words if len(w) > 3])

                # Deduplicate
                keywords = list(set(keywords))

            return keywords[:5]  # Limit to top 5 to avoid too many queries

        except Exception as e:
            logger.warning(f"LLM keyword extraction failed: {e}, using fallback")

            # Fallback: simple extraction but try to preserve phrases
            words = query.split()
            keywords = []

            # Extract 2-3 word phrases
            for i in range(len(words) - 1):
                phrase = f"{words[i]} {words[i+1]}"
                if len(phrase) > 5:
                    keywords.append(phrase)

            # Add individual words
            keywords.extend([w.strip("?.,!") for w in words if len(w) > 3])

            return keywords[:5]

    def close(self):
        """Close connections."""
        if self.milvus_client:
            self.milvus_client.close()
        if self.graph_client:
            self.graph_client.close()
