"""Milvus client for hybrid vector search (dense + sparse)."""

from typing import List, Dict, Optional
from pymilvus import (
    connections,
    Collection,
    CollectionSchema,
    FieldSchema,
    DataType,
    utility
)
from pymilvus.model.sparse import BM25EmbeddingFunction
from langchain_google_genai import GoogleGenerativeAIEmbeddings
from src.config.settings import settings
from src.utils.logger import app_logger as logger
from google.genai import types


class MilvusClient:
    """Client for Milvus vector database with hybrid search support."""

    def __init__(self, host: str = None, port: int = None, collection_name: str = None):
        """
        Initialize Milvus client.

        Args:
            host: Milvus host (ignored if uri is set)
            port: Milvus port (ignored if uri is set)
            collection_name: Name of the collection
        """
        self.uri = settings.milvus_uri
        self.token = settings.milvus_token
        self.db_name = settings.milvus_db
        self.host = host or settings.milvus_host
        self.port = port or settings.milvus_port
        self.collection_name = collection_name or settings.milvus_collection_name

        # Connect to Milvus
        self._connect()

        # Initialize embeddings
        self.dense_embedder = GoogleGenerativeAIEmbeddings(
            model=settings.embedding_model,
            google_api_key=settings.google_api_key,
            output_dimensionality=768,
            task_type="retrieval_document"
        )

        # Initialize BM25 for sparse vectors
        self.sparse_embedder = BM25EmbeddingFunction()

        # Collection reference - try to load existing collection
        self.collection = None
        self._load_collection()

        logger.info(f"MilvusClient initialized (collection={self.collection_name})")

    def _load_collection(self):
        """Load existing collection if it exists."""
        try:
            if utility.has_collection(self.collection_name):
                self.collection = Collection(self.collection_name)
                self.collection.load()
                logger.info(f"Loaded existing collection: {self.collection_name}")
            else:
                logger.warning(f"Collection {self.collection_name} does not exist. Create it before querying.")
        except Exception as e:
            logger.warning(f"Could not load collection: {e}")

    def _connect(self):
        """Connect to Milvus server using URI or host/port."""
        try:
            # If URI is provided, use it (supports remote Milvus servers)
            if self.uri:
                # Some deployments provide an http(s) URI (e.g. http://host:19530)
                # pymilvus prefers host/port style for gRPC connections. Try to
                # parse http(s) URIs and fall back to passing the URI directly.
                from urllib.parse import urlparse

                parsed = urlparse(self.uri)
                if parsed.scheme in ("http", "https") and parsed.hostname and parsed.port:
                    # Use host/port connect for compatibility
                    connect_params = {
                        "alias": "default",
                        "host": parsed.hostname,
                        "port": parsed.port,
                    }
                else:
                    connect_params = {
                        "alias": "default",
                        "uri": self.uri,
                    }

                # Add token if provided
                if self.token:
                    connect_params["token"] = self.token

                # Add database name if provided
                if self.db_name and self.db_name != "default":
                    connect_params["db_name"] = self.db_name

                connections.connect(**connect_params)
                logger.info(f"Connected to Milvus at {self.uri} (db={self.db_name})")
            else:
                # Fall back to traditional host/port connection
                connections.connect(
                    alias="default",
                    host=self.host,
                    port=self.port
                )
                logger.info(f"Connected to Milvus at {self.host}:{self.port}")
        except Exception as e:
            logger.error(f"Failed to connect to Milvus: {e}")
            raise

    def _ensure_connection(self):
        """Ensure Milvus connection is active, reconnect if needed."""
        try:
            # Check if connection exists
            conns = connections.list_connections()
            if "default" not in [conn[0] for conn in conns]:
                logger.warning("Milvus connection lost, reconnecting...")
                self._connect()
                # Reinitialize collection object after reconnection
                if utility.has_collection(self.collection_name):
                    self.collection = Collection(self.collection_name)
                    self.collection.load()
                    logger.info(f"Reinitialized collection: {self.collection_name}")
        except:
            logger.warning("Milvus connection check failed, reconnecting...")
            try:
                self._connect()
                # Reinitialize collection object after reconnection
                if utility.has_collection(self.collection_name):
                    self.collection = Collection(self.collection_name)
                    self.collection.load()
                    logger.info(f"Reinitialized collection: {self.collection_name}")
            except:
                pass  # Will fail on actual operation if still broken

    def create_collection(self, drop_existing: bool = False):
        """
        Create Milvus collection with hybrid search schema.

        Args:
            drop_existing: Whether to drop existing collection
        """
        if drop_existing and utility.has_collection(self.collection_name):
            utility.drop_collection(self.collection_name)
            logger.info(f"Dropped existing collection: {self.collection_name}")

        if utility.has_collection(self.collection_name):
            logger.info(f"Collection {self.collection_name} already exists")
            self.collection = Collection(self.collection_name)
            return

        # Define schema
        fields = [
            FieldSchema(name="id", dtype=DataType.VARCHAR, is_primary=True, max_length=256),
            FieldSchema(name="chunk_type", dtype=DataType.VARCHAR, max_length=50),
            FieldSchema(name="parent_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="paper_id", dtype=DataType.VARCHAR, max_length=256),
            FieldSchema(name="section_name", dtype=DataType.VARCHAR, max_length=200),
            FieldSchema(name="section_type", dtype=DataType.VARCHAR, max_length=100),
            FieldSchema(name="text", dtype=DataType.VARCHAR, max_length=65535),
            FieldSchema(name="dense_vector", dtype=DataType.FLOAT_VECTOR, dim=settings.embedding_dimension),
            FieldSchema(name="sparse_vector", dtype=DataType.SPARSE_FLOAT_VECTOR),
            FieldSchema(name="metadata", dtype=DataType.JSON),
            FieldSchema(name="chunk_index", dtype=DataType.INT64)
        ]

        schema = CollectionSchema(fields, description="Legal research papers with hybrid search")

        # Create collection
        self.collection = Collection(self.collection_name, schema)
        logger.info(f"Created collection: {self.collection_name}")

        # Create indexes
        self._create_indexes()

    def _create_indexes(self):
        """Create indexes for dense and sparse vectors."""
        # Dense vector index (HNSW for fast ANN search)
        dense_index_params = {
            "index_type": "HNSW",
            "metric_type": "COSINE",
            "params": {
                "M": 16,  # Number of connections per layer
                "efConstruction": 256  # Construction time accuracy
            }
        }

        self.collection.create_index(
            field_name="dense_vector",
            index_params=dense_index_params
        )
        logger.info("Created dense vector index (HNSW)")

        # Sparse vector index (for BM25-like retrieval)
        sparse_index_params = {
            "index_type": "SPARSE_INVERTED_INDEX",
            "metric_type": "IP"  # Inner product
        }

        self.collection.create_index(
            field_name="sparse_vector",
            index_params=sparse_index_params
        )
        logger.info("Created sparse vector index")

        # Load collection into memory
        self.collection.load()
        logger.info("Collection loaded into memory")

    def fit_bm25(self, texts: List[str]):
        """
        Fit BM25 model on document corpus.

        Args:
            texts: List of text strings to fit BM25
        """
        logger.info(f"Fitting BM25 on {len(texts)} documents")
        self.sparse_embedder.fit(texts)
        logger.info("BM25 model fitted")

    def insert_chunks(self, chunks: List[Dict], fit_bm25: bool = True):
        """
        Insert chunks into Milvus with both dense and sparse embeddings.

        Args:
            chunks: List of chunk dictionaries
            fit_bm25: Whether to fit BM25 on the texts
        """
        if not chunks:
            logger.warning("No chunks to insert")
            return

        # Ensure connection is active
        self._ensure_connection()

        logger.info(f"Inserting {len(chunks)} chunks into Milvus")

        # Ensure collection exists and is loaded
        if not self.collection:
            self.create_collection()

        # Extract texts for embedding
        texts = [chunk["text"] for chunk in chunks]

        # Fit BM25 if requested
        if fit_bm25:
            self.fit_bm25(texts)

        # Generate dense embeddings
        logger.info("Generating dense embeddings...")
        dense_vectors = self.dense_embedder.embed_documents(texts)

        # Generate sparse embeddings
        logger.info("Generating sparse embeddings...")
        sparse_vectors_raw = self.sparse_embedder.encode_documents(texts)

        # Convert scipy sparse arrays to Milvus format
        sparse_vectors = []
        for sparse_vec in sparse_vectors_raw:
            # Convert scipy sparse array to dict format {index: value}
            if hasattr(sparse_vec, 'tocoo'):
                # It's a scipy sparse matrix
                coo = sparse_vec.tocoo()
                sparse_dict = {int(idx): float(val) for idx, val in zip(coo.col, coo.data)}
            else:
                # Already in correct format or dict
                sparse_dict = sparse_vec
            sparse_vectors.append(sparse_dict)

        # Prepare data for insertion
        entities = [
            [chunk["id"] for chunk in chunks],  # ids
            [chunk.get("chunk_type", "child") for chunk in chunks],  # chunk_type
            [chunk.get("parent_id") or "" for chunk in chunks],  # parent_id (handle None)
            [chunk["paper_id"] for chunk in chunks],  # paper_id
            [chunk.get("section_name", "") for chunk in chunks],  # section_name
            [chunk.get("section_type", "other") for chunk in chunks],  # section_type
            texts,  # text
            dense_vectors,  # dense_vector
            sparse_vectors,  # sparse_vector
            [chunk.get("metadata", {}) for chunk in chunks],  # metadata
            [chunk.get("chunk_index", 0) for chunk in chunks]  # chunk_index
        ]

        # Insert into collection
        self.collection.insert(entities)
        self.collection.flush()

        logger.info(f"Successfully inserted {len(chunks)} chunks")

    def hybrid_search(
        self,
        query: str,
        limit: int = 10,
        rerank_k: int = 5,
        filter_expr: str = None
    ) -> List[Dict]:
        """
        Perform hybrid search combining dense and sparse retrieval.

        Args:
            query: Search query
            limit: Number of results from each search
            rerank_k: Number of final results after reranking
            filter_expr: Optional filter expression

        Returns:
            List of search results with scores
        """
        # Ensure connection is active
        self._ensure_connection()

        if not self.collection:
            raise ValueError("Collection not initialized")

        logger.info(f"Hybrid search: '{query}' (limit={limit}, rerank={rerank_k})")

        # Generate query embeddings
        dense_query_vector = self.dense_embedder.embed_query(query)
        sparse_query_vector_raw = self.sparse_embedder.encode_queries([query])[0]

        # Convert sparse query vector to Milvus format
        if hasattr(sparse_query_vector_raw, 'tocoo'):
            coo = sparse_query_vector_raw.tocoo()
            sparse_query_vector = {int(idx): float(val) for idx, val in zip(coo.col, coo.data)}
        else:
            sparse_query_vector = sparse_query_vector_raw

        # Define search parameters
        dense_search_params = {"metric_type": "COSINE", "params": {"ef": 64}}
        sparse_search_params = {"metric_type": "IP"}

        # Ensure collection is loaded
        self.collection.load()

        # Perform hybrid search using RRF (Reciprocal Rank Fusion)
        from pymilvus import AnnSearchRequest, RRFRanker

        dense_req = AnnSearchRequest(
            data=[dense_query_vector],
            anns_field="dense_vector",
            param=dense_search_params,
            limit=limit,
            expr=filter_expr
        )

        sparse_req = AnnSearchRequest(
            data=[sparse_query_vector],
            anns_field="sparse_vector",
            param=sparse_search_params,
            limit=limit,
            expr=filter_expr
        )

        # Execute hybrid search with RRF reranking
        results = self.collection.hybrid_search(
            reqs=[dense_req, sparse_req],
            rerank=RRFRanker(),
            limit=rerank_k,
            output_fields=["id", "text", "chunk_type", "parent_id", "paper_id", "section_name", "section_type", "metadata"]
        )[0]  # Get first query results

        # Format results
        formatted_results = []
        for hit in results:
            result = {
                "id": hit.entity.get("id"),
                "text": hit.entity.get("text"),
                "chunk_type": hit.entity.get("chunk_type"),
                "parent_id": hit.entity.get("parent_id"),
                "paper_id": hit.entity.get("paper_id"),
                "section_name": hit.entity.get("section_name"),
                "section_type": hit.entity.get("section_type"),
                "metadata": hit.entity.get("metadata"),
                "score": hit.score
            }
            formatted_results.append(result)

        logger.info(f"Found {len(formatted_results)} results")
        return formatted_results

    def get_parent_chunks(self, parent_ids: List[str]) -> List[Dict]:
        """
        Retrieve parent chunks by IDs.

        Args:
            parent_ids: List of parent chunk IDs

        Returns:
            List of parent chunks
        """
        if not parent_ids:
            return []

        # Ensure connection is active
        self._ensure_connection()

        # Build expression for query
        expr = f"id in {parent_ids}"

        results = self.collection.query(
            expr=expr,
            output_fields=["id", "text", "chunk_type", "paper_id", "section_name", "section_type", "metadata"]
        )

        return results

    def delete_by_paper_id(self, paper_id: str):
        """
        Delete all chunks for a paper.

        Args:
            paper_id: Paper identifier
        """
        expr = f'paper_id == "{paper_id}"'
        self.collection.delete(expr)
        logger.info(f"Deleted chunks for paper: {paper_id}")

    def get_stats(self) -> Dict:
        """Get collection statistics."""
        try:
            # Check if collection exists
            if not self.collection:
                # Try to load existing collection
                if utility.has_collection(self.collection_name):
                    self.collection = Collection(self.collection_name)
                else:
                    return {
                        "collection_name": self.collection_name,
                        "num_entities": 0,
                        "loaded": False,
                        "exists": False
                    }

            stats = {
                "collection_name": self.collection_name,
                "num_entities": self.collection.num_entities,
                "loaded": utility.load_state(self.collection_name),
                "exists": True
            }
            return stats
        except Exception as e:
            logger.warning(f"Could not get Milvus stats: {e}")
            return {
                "collection_name": self.collection_name,
                "num_entities": 0,
                "loaded": False,
                "exists": False,
                "error": str(e)
            }

    def close(self):
        """
        Close Milvus connection.

        NOTE: In a long-running server, DON'T call this method.
        Pymilvus uses a global connection registry with aliases.
        Disconnecting affects ALL MilvusClient instances sharing the same alias.
        Leave connections open for connection pooling and reuse.
        """
        # DO NOT disconnect in a server environment
        # connections.disconnect("default")
        logger.debug("MilvusClient.close() called (no-op in server mode)")

