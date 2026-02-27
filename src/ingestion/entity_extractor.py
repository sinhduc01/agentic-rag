"""Entity extraction for legal research documents using Gemini."""

import json
from typing import List, Dict
from pydantic import BaseModel, Field
from langchain_google_genai import ChatGoogleGenerativeAI
from src.config.settings import settings
from src.config.prompts import LEGAL_ENTITY_EXTRACTION_PROMPT
from src.utils.logger import app_logger as logger


class LegalEntity(BaseModel):
    """Model for a legal entity extracted from text."""

    type: str = Field(default="", description="Type of entity: case_law, statute, concept, authority, argument, or jurisdiction")
    name: str = Field(default="", description="Short identifier for the entity")
    description: str = Field(default="", description="Brief context (1-2 sentences)")
    confidence: float = Field(default=0.8, ge=0.0, le=1.0, description="Confidence score 0.0-1.0")
    context: str = Field(default="", description="The sentence/phrase where it appears")
    metadata: Dict = Field(default_factory=dict, description="Additional metadata specific to entity type")


class EntitiesResponse(BaseModel):
    """Wrapper model for list of entities."""
    entities: List[LegalEntity] = Field(description="List of extracted legal entities")


class EntityExtractor:
    """Extracts legal entities from document chunks using Gemini."""

    def __init__(self, api_key: str = None):
        """
        Initialize the entity extractor.

        Args:
            api_key: Google API key (uses settings if not provided)
        """
        api_key = api_key or settings.google_api_key

        # Use Gemini Flash for entity extraction (faster and cheaper)
        self.llm = ChatGoogleGenerativeAI(
            model="gemini-2.5-flash",
            google_api_key=api_key,
            temperature=0,  # Deterministic extraction
            max_output_tokens=2048
        )

        # Configure for structured output with wrapper model
        self.extractor = self.llm.with_structured_output(EntitiesResponse)

        logger.info("EntityExtractor initialized with Gemini Flash")

    def extract(self, text: str, section: str = "unknown", chunk_id: str = None) -> List[Dict]:
        """
        Extract legal entities from text.

        Args:
            text: Text to extract entities from
            section: Section name/type
            chunk_id: Optional chunk identifier

        Returns:
            List of extracted entities as dictionaries
        """
        if not text or len(text.strip()) < 50:
            logger.warning(f"Text too short for extraction: {len(text)} chars")
            return []

        logger.info(f"Extracting entities from {section} section")

        try:
            # Format prompt
            prompt = LEGAL_ENTITY_EXTRACTION_PROMPT.format(
                section_name=section,
                text=text
            )

            # Extract entities (returns EntitiesResponse)
            response = self.extractor.invoke(prompt)

            # Convert to dictionaries and add metadata
            # Filter out incomplete entities (missing required fields)
            entity_dicts = []
            for entity in response.entities:
                # Skip completely empty entities or entities missing critical fields
                if not entity:
                    logger.warning(f"Skipping null/empty entity")
                    continue

                # Skip entities with empty type, name, or description
                if not entity.type or not entity.name or not entity.description:
                    logger.warning(f"Skipping incomplete entity: type='{entity.type}', name='{entity.name}', description='{entity.description}'")
                    continue

                # Skip entities with only whitespace
                if not entity.type.strip() or not entity.name.strip() or not entity.description.strip():
                    logger.warning(f"Skipping whitespace-only entity: type='{entity.type}', name='{entity.name}'")
                    continue

                entity_dict = entity.model_dump()
                entity_dict["source_chunk_id"] = chunk_id
                entity_dict["source_section"] = section

                # Enhance metadata based on entity type
                entity_dict["metadata"] = self._enhance_metadata(entity)

                entity_dicts.append(entity_dict)

            logger.info(f"Extracted {len(entity_dicts)} valid entities from {section}")
            return entity_dicts

        except Exception as e:
            logger.error(f"Entity extraction failed: {str(e)}")
            return []

    def extract_batch(self, chunks: List[Dict]) -> Dict[str, List[Dict]]:
        """
        Extract entities from multiple chunks.

        Args:
            chunks: List of chunk dictionaries with 'id', 'text', 'section_name'

        Returns:
            Dictionary mapping chunk_id to list of entities
        """
        logger.info(f"Batch extracting entities from {len(chunks)} chunks")

        entities_by_chunk = {}

        for chunk in chunks:
            chunk_id = chunk.get("id")
            text = chunk.get("text", "")
            section = chunk.get("section_name", "unknown")

            entities = self.extract(text, section, chunk_id)
            entities_by_chunk[chunk_id] = entities

        total_entities = sum(len(ents) for ents in entities_by_chunk.values())
        logger.info(f"Extracted {total_entities} total entities from {len(chunks)} chunks")

        return entities_by_chunk

    def _enhance_metadata(self, entity: LegalEntity) -> Dict:
        """
        Add type-specific metadata to entities.

        Args:
            entity: Entity object

        Returns:
            Enhanced metadata dictionary
        """
        metadata = entity.metadata.copy()

        if entity.type == "case_law":
            # Try to extract case citation components
            metadata["entity_subtype"] = "case"
            # Could add citation parsing here

        elif entity.type == "statute":
            metadata["entity_subtype"] = "legislation"
            # Could add statute parsing here

        elif entity.type == "concept":
            metadata["entity_subtype"] = "legal_concept"

        elif entity.type == "authority":
            metadata["entity_subtype"] = "legal_authority"

        elif entity.type == "argument":
            metadata["entity_subtype"] = "claim"

        elif entity.type == "jurisdiction":
            metadata["entity_subtype"] = "jurisdiction"

        return metadata

    def deduplicate_entities(self, entities: List[Dict], similarity_threshold: float = 0.9) -> List[Dict]:
        """
        Deduplicate similar entities based on name and type.

        Args:
            entities: List of entity dictionaries
            similarity_threshold: Similarity threshold for deduplication (0-1)

        Returns:
            Deduplicated list of entities
        """
        if not entities:
            return []

        # Simple deduplication based on exact name and type match
        # For more advanced: could use embedding similarity

        seen = {}
        deduplicated = []

        for entity in entities:
            key = (entity["type"], entity["name"].lower().strip())

            if key not in seen:
                seen[key] = entity
                deduplicated.append(entity)
            else:
                # Merge contexts if duplicate found
                existing = seen[key]
                existing["context"] += f" | {entity['context']}"
                # Average confidence
                existing["confidence"] = (existing["confidence"] + entity["confidence"]) / 2

        logger.info(f"Deduplicated {len(entities)} entities to {len(deduplicated)}")
        return deduplicated

    def extract_relationships(self, entities: List[Dict], text: str) -> List[Dict]:
        """
        Extract relationships between entities within the same text.

        Args:
            entities: List of extracted entities
            text: Source text

        Returns:
            List of relationship dictionaries
        """
        if len(entities) < 2:
            return []

        relationships = []

        # Simple co-occurrence based relationships
        # More advanced: could use Gemini to identify specific relationship types

        for i, entity1 in enumerate(entities):
            for entity2 in entities[i+1:]:
                # Check if both entities appear in same context
                if self._entities_related(entity1, entity2, text):
                    relationship = {
                        "source": entity1["name"],
                        "source_type": entity1["type"],
                        "target": entity2["name"],
                        "target_type": entity2["type"],
                        "relationship": "MENTIONED_WITH",
                        "context": text[:200]  # Store some context
                    }
                    relationships.append(relationship)

        logger.info(f"Extracted {len(relationships)} relationships from {len(entities)} entities")
        return relationships

    def _entities_related(self, entity1: Dict, entity2: Dict, text: str) -> bool:
        """
        Check if two entities are related based on proximity in text.

        Args:
            entity1, entity2: Entity dictionaries
            text: Source text

        Returns:
            True if entities are related
        """
        # Find positions of entities in text
        try:
            pos1 = text.lower().find(entity1["name"].lower())
            pos2 = text.lower().find(entity2["name"].lower())

            if pos1 == -1 or pos2 == -1:
                return False

            # Consider related if within 500 characters
            return abs(pos1 - pos2) < 500

        except:
            return False
