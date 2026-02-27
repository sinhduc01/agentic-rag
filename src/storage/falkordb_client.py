"""FalkorDB client for legal document knowledge graph."""

from typing import List, Dict, Optional
import json
from falkordb import FalkorDB
from src.config.settings import settings
from src.utils.logger import app_logger as logger


class FalkorDBClient:
    """Client for FalkorDB graph database storing legal document relationships."""

    def __init__(self, host: str = None, port: int = None, graph_name: str = None):
        """
        Initialize FalkorDB client.

        Args:
            host: FalkorDB host
            port: FalkorDB port
            graph_name: Name of the graph to use
        """
        self.host = host or settings.falkordb_host
        self.port = port or settings.falkordb_port
        self.graph_name = graph_name or settings.falkordb_graph_name

        try:
            # Connect to FalkorDB
            self.db = FalkorDB(host=self.host, port=self.port)
            # Select graph
            self.graph = self.db.select_graph(self.graph_name)
            logger.info(f"Connected to FalkorDB at {self.host}:{self.port}, graph={self.graph_name}")
        except Exception as e:
            logger.error(f"Failed to connect to FalkorDB: {e}")
            raise

    def close(self):
        """
        Close FalkorDB connection.

        NOTE: In a long-running server, DON'T call this method.
        FalkorDB maintains connection pools, and closing creates overhead.
        """
        logger.debug("FalkorDBClient.close() called (no-op in server mode)")

    def _parse_entity(self, entity_node) -> Dict:
        """
        Parse an entity node, converting JSON metadata back to dict.

        Args:
            entity_node: FalkorDB entity node

        Returns:
            Entity dictionary with parsed metadata
        """
        # FalkorDB returns nodes as objects with .properties
        if hasattr(entity_node, 'properties'):
            entity_dict = dict(entity_node.properties)
        else:
            entity_dict = dict(entity_node)

        # Parse metadata from JSON string back to dict
        if "metadata" in entity_dict and isinstance(entity_dict["metadata"], str):
            try:
                entity_dict["metadata"] = json.loads(entity_dict["metadata"])
            except:
                pass  # If parsing fails, keep as string
        return entity_dict

    def initialize_schema(self):
        """
        Create constraints and indexes for the graph schema.

        Note: FalkorDB has different constraint syntax than Neo4j.
        """
        # FalkorDB uses different index creation syntax
        # Creating indexes for better query performance
        queries = [
            # Create indexes (FalkorDB uses CREATE INDEX syntax)
            "CREATE INDEX FOR (p:Paper) ON (p.id)",
            "CREATE INDEX FOR (e:Entity) ON (e.id)",
            "CREATE INDEX FOR (s:Section) ON (s.id)",
            "CREATE INDEX FOR (p:Paper) ON (p.title)",
            "CREATE INDEX FOR (e:Entity) ON (e.type)",
            "CREATE INDEX FOR (e:Entity) ON (e.name)",
            "CREATE INDEX FOR (s:Section) ON (s.paper_id)"
        ]

        for query in queries:
            try:
                self.graph.query(query)
            except Exception as e:
                # Continue if index already exists
                logger.warning(f"Schema initialization warning: {e}")

        logger.info("FalkorDB schema initialized")

    def create_paper_node(self, paper_data: Dict) -> str:
        """
        Create a Paper node.

        Args:
            paper_data: Dictionary with paper metadata

        Returns:
            Paper ID
        """
        paper_id = paper_data.get("id")

        query = """
        CREATE (p:Paper {
            id: $id,
            title: $title,
            authors: $authors,
            year: $year,
            source: $source,
            doi: $doi,
            filename: $filename,
            num_pages: $num_pages,
            created_at: timestamp()
        })
        RETURN p.id AS id
        """

        params = {
            "id": paper_id,
            "title": paper_data.get("title", ""),
            "authors": json.dumps(paper_data.get("authors", [])),
            "year": paper_data.get("year"),
            "source": paper_data.get("source", ""),
            "doi": paper_data.get("doi", ""),
            "filename": paper_data.get("filename", ""),
            "num_pages": paper_data.get("num_pages", 0)
        }

        result = self.graph.query(query, params)
        logger.info(f"Created paper node: {paper_id}")
        return paper_id

    def create_section_node(self, section_data: Dict, paper_id: str) -> str:
        """
        Create a Section node and link to Paper.

        Args:
            section_data: Dictionary with section data
            paper_id: ID of parent paper

        Returns:
            Section ID
        """
        section_id = section_data.get("id")

        query = """
        MATCH (p:Paper {id: $paper_id})
        CREATE (s:Section {
            id: $id,
            paper_id: $paper_id,
            title: $title,
            section_type: $section_type,
            level: $level,
            chunk_count: $chunk_count
        })
        CREATE (p)-[:HAS_SECTION]->(s)
        RETURN s.id AS id
        """

        params = {
            "paper_id": paper_id,
            "id": section_id,
            "title": section_data.get("title", ""),
            "section_type": section_data.get("type", "unknown"),
            "level": section_data.get("level", 1),
            "chunk_count": section_data.get("chunk_count", 0)
        }

        result = self.graph.query(query, params)
        return section_id

    def create_entity_node(self, entity_data: Dict) -> str:
        """
        Create an Entity node.

        Args:
            entity_data: Dictionary with entity data (must have 'id')

        Returns:
            Entity ID
        """
        entity_id = entity_data.get("id")

        # Serialize metadata to JSON string
        entity_data_copy = entity_data.copy()
        if "metadata" in entity_data_copy and isinstance(entity_data_copy["metadata"], dict):
            entity_data_copy["metadata"] = json.dumps(entity_data_copy["metadata"])

        query = """
        MERGE (e:Entity {id: $id})
        SET e.type = $type,
            e.name = $name,
            e.description = $description,
            e.confidence = $confidence,
            e.context = $context,
            e.metadata = $metadata
        RETURN e.id AS id
        """

        params = {
            "id": entity_id,
            "type": entity_data_copy.get("type", ""),
            "name": entity_data_copy.get("name", ""),
            "description": entity_data_copy.get("description", ""),
            "confidence": entity_data_copy.get("confidence", 0.0),
            "context": entity_data_copy.get("context", ""),
            "metadata": entity_data_copy.get("metadata", "{}")
        }

        result = self.graph.query(query, params)
        return entity_id

    def link_entity_to_section(self, entity_id: str, section_id: str, chunk_id: str):
        """
        Create relationship between Entity and Section.

        Args:
            entity_id: Entity ID
            section_id: Section ID
            chunk_id: Chunk ID where entity was found
        """
        query = """
        MATCH (e:Entity {id: $entity_id})
        MATCH (s:Section {id: $section_id})
        MERGE (e)-[:MENTIONED_IN {chunk_id: $chunk_id}]->(s)
        """

        params = {
            "entity_id": entity_id,
            "section_id": section_id,
            "chunk_id": chunk_id
        }

        self.graph.query(query, params)

    def link_entity_to_paper(self, entity_id: str, paper_id: str):
        """
        Create relationship between Entity and Paper.

        Args:
            entity_id: Entity ID
            paper_id: Paper ID
        """
        query = """
        MATCH (e:Entity {id: $entity_id})
        MATCH (p:Paper {id: $paper_id})
        MERGE (p)-[:CONTAINS_ENTITY]->(e)
        """

        params = {
            "entity_id": entity_id,
            "paper_id": paper_id
        }

        self.graph.query(query, params)

    def query_by_paper(self, paper_id: str) -> Dict:
        """
        Query all data for a specific paper.

        Args:
            paper_id: Paper ID

        Returns:
            Dictionary with paper, sections, and entities
        """
        query = """
        MATCH (p:Paper {id: $paper_id})
        OPTIONAL MATCH (p)-[:HAS_SECTION]->(s:Section)
        OPTIONAL MATCH (p)-[:CONTAINS_ENTITY]->(e:Entity)
        RETURN p, collect(DISTINCT s) AS sections, collect(DISTINCT e) AS entities
        """

        params = {"paper_id": paper_id}
        result = self.graph.query(query, params)

        if not result.result_set:
            return None

        row = result.result_set[0]

        return {
            "paper": self._parse_entity(row[0]) if row[0] else None,
            "sections": [self._parse_entity(s) for s in row[1] if s],
            "entities": [self._parse_entity(e) for e in row[2] if e]
        }

    def find_related_entities(self, entity_name: str, limit: int = 10) -> List[Dict]:
        """
        Find entities related to a given entity name.

        Args:
            entity_name: Name of the entity
            limit: Maximum results

        Returns:
            List of related entities
        """
        query = """
        MATCH (e1:Entity {name: $name})-[:MENTIONED_IN]->(s:Section)<-[:MENTIONED_IN]-(e2:Entity)
        WHERE e1.id <> e2.id
        RETURN DISTINCT e2
        LIMIT $limit
        """

        params = {
            "name": entity_name,
            "limit": limit
        }

        result = self.graph.query(query, params)

        entities = []
        for row in result.result_set:
            entities.append(self._parse_entity(row[0]))

        return entities

    def find_entities_by_type(self, entity_type: str, limit: int = 10) -> List[Dict]:
        """
        Find entities of a specific type.

        Args:
            entity_type: Type of entity (e.g., 'statute', 'case_law')
            limit: Maximum results

        Returns:
            List of entities
        """
        query = """
        MATCH (e:Entity {type: $type})
        RETURN e
        LIMIT $limit
        """

        params = {
            "type": entity_type,
            "limit": limit
        }

        result = self.graph.query(query, params)

        entities = []
        for row in result.result_set:
            entities.append(self._parse_entity(row[0]))

        return entities

    def get_stats(self) -> Dict:
        """Get graph statistics."""
        try:
            queries = {
                "num_papers": "MATCH (p:Paper) RETURN count(p) AS count",
                "num_sections": "MATCH (s:Section) RETURN count(s) AS count",
                "num_entities": "MATCH (e:Entity) RETURN count(e) AS count",
                "num_relationships": "MATCH ()-[r]->() RETURN count(r) AS count"
            }

            stats = {}
            for key, query in queries.items():
                result = self.graph.query(query)
                if result.result_set:
                    stats[key] = result.result_set[0][0]
                else:
                    stats[key] = 0

            return stats

        except Exception as e:
            logger.error(f"Failed to get stats: {e}")
            return {
                "num_papers": 0,
                "num_sections": 0,
                "num_entities": 0,
                "num_relationships": 0,
                "error": str(e)
            }
