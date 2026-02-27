"""Parent-child chunking for legal research documents."""

import re
import uuid
from typing import Dict, List
from langchain_text_splitters import RecursiveCharacterTextSplitter
import tiktoken
from src.config.settings import settings
from src.utils.logger import app_logger as logger


class ParentChildChunker:
    """
    Creates parent and child chunks from legal documents.

    Parent chunks provide broader context (sections),
    Child chunks enable precise retrieval (paragraphs).
    """

    def __init__(
        self,
        child_size: int = None,
        child_overlap: int = None,
        parent_sizes: Dict[str, int] = None
    ):
        """
        Initialize the chunker.

        Args:
            child_size: Token size for child chunks
            child_overlap: Token overlap between child chunks
            parent_sizes: Dictionary mapping section types to parent chunk sizes
        """
        self.child_size = child_size or settings.child_chunk_size
        self.child_overlap = child_overlap or settings.child_chunk_overlap

        # Default parent sizes for different legal document sections
        self.parent_sizes = parent_sizes or {
            "abstract": 1024,
            "introduction": 2048,
            "methodology": 2048,
            "literature_review": 2048,
            "analysis": 3072,  # Legal analysis often detailed
            "findings": 2048,
            "case_law": 3072,  # Case discussions need more context
            "statutory": 2048,
            "discussion": 2048,
            "conclusion": 1024,
            "references": 512,
            "other": 2048
        }

        # Initialize tokenizer (using cl100k_base which is compatible with Gemini)
        try:
            self.tokenizer = tiktoken.get_encoding("cl100k_base")
        except:
            logger.warning("Failed to load tiktoken encoding, using approximate token count")
            self.tokenizer = None

        # Child splitter
        self.child_splitter = RecursiveCharacterTextSplitter(
            chunk_size=self.child_size,
            chunk_overlap=self.child_overlap,
            length_function=self._token_length,
            separators=["\n\n", "\n", ". ", " ", ""]
        )

        logger.info(f"ParentChildChunker initialized (child_size={self.child_size})")

    def _token_length(self, text: str) -> int:
        """Calculate token length of text."""
        if self.tokenizer:
            return len(self.tokenizer.encode(text))
        else:
            # Approximate: 1 token ≈ 4 characters
            return len(text) // 4

    def chunk_document(
        self,
        markdown: str,
        structure: List[Dict],
        paper_id: str = None
    ) -> Dict[str, List[Dict]]:
        """
        Create parent and child chunks from a document.

        Args:
            markdown: Full markdown text
            structure: Section structure from PDF converter
            paper_id: Unique document identifier

        Returns:
            Dictionary with 'parents' and 'children' lists
        """
        paper_id = paper_id or str(uuid.uuid4())
        logger.info(f"Chunking document: {paper_id}")

        # Split document by sections
        sections = self._split_by_sections(markdown, structure)

        all_chunks = {
            "parents": [],
            "children": [],
            "paper_id": paper_id
        }

        for section in sections:
            section_type = section.get("type", "other")
            parent_size = self.parent_sizes.get(section_type, 2048)

            # Create parent chunks for this section
            parent_splitter = RecursiveCharacterTextSplitter(
                chunk_size=parent_size,
                chunk_overlap=256,  # Larger overlap for parent chunks
                length_function=self._token_length,
                separators=["\n\n", "\n", ". ", " ", ""]
            )

            parent_texts = parent_splitter.split_text(section["content"])

            # Process each parent chunk
            for parent_idx, parent_text in enumerate(parent_texts):
                parent_id = f"{paper_id}_section_{section['id']}_parent_{parent_idx}"

                # Create parent chunk metadata
                parent_chunk = {
                    "id": parent_id,
                    "paper_id": paper_id,
                    "chunk_type": "parent",
                    "text": parent_text,
                    "section_name": section["title"],
                    "section_type": section_type,
                    "parent_id": None,  # Parent chunks have no parent
                    "chunk_index": parent_idx,
                    "metadata": {
                        "section_level": section.get("level", 1),
                        "page": section.get("page"),
                        "token_count": self._token_length(parent_text)
                    }
                }

                all_chunks["parents"].append(parent_chunk)

                # Create child chunks from this parent
                child_texts = self.child_splitter.split_text(parent_text)

                for child_idx, child_text in enumerate(child_texts):
                    child_id = f"{parent_id}_child_{child_idx}"

                    child_chunk = {
                        "id": child_id,
                        "paper_id": paper_id,
                        "chunk_type": "child",
                        "text": child_text,
                        "section_name": section["title"],
                        "section_type": section_type,
                        "parent_id": parent_id,  # Link to parent
                        "chunk_index": child_idx,
                        "metadata": {
                            "section_level": section.get("level", 1),
                            "page": section.get("page"),
                            "token_count": self._token_length(child_text)
                        }
                    }

                    all_chunks["children"].append(child_chunk)

        logger.info(
            f"Created {len(all_chunks['parents'])} parent chunks "
            f"and {len(all_chunks['children'])} child chunks"
        )

        return all_chunks

    def _split_by_sections(self, markdown: str, structure: List[Dict]) -> List[Dict]:
        """
        Split markdown into sections based on structure.

        Args:
            markdown: Full markdown text
            structure: Section hierarchy

        Returns:
            List of sections with content
        """
        if not structure:
            # No structure, treat as single section
            return [{
                "id": 0,
                "title": "Full Document",
                "type": "other",
                "content": markdown,
                "level": 1
            }]

        sections = []
        lines = markdown.split("\n")

        # Build section boundaries
        section_starts = []
        for section in structure:
            title_pattern = re.escape(section["title"])
            for line_idx, line in enumerate(lines):
                if re.search(title_pattern, line, re.IGNORECASE):
                    section_starts.append({
                        "line": line_idx,
                        "title": section["title"],
                        "type": section["type"],
                        "level": section["level"],
                        "page": section.get("page")
                    })
                    break

        # Extract content for each section
        for idx, section_info in enumerate(section_starts):
            start_line = section_info["line"]
            end_line = section_starts[idx + 1]["line"] if idx + 1 < len(section_starts) else len(lines)

            content = "\n".join(lines[start_line:end_line]).strip()

            # Remove the heading from content
            content_lines = content.split("\n")
            if content_lines:
                content = "\n".join(content_lines[1:]).strip()

            if content:  # Only add sections with content
                sections.append({
                    "id": idx,
                    "title": section_info["title"],
                    "type": section_info["type"],
                    "level": section_info["level"],
                    "page": section_info.get("page"),
                    "content": content
                })

        # If no sections found, use entire document
        if not sections:
            sections = [{
                "id": 0,
                "title": "Full Document",
                "type": "other",
                "content": markdown,
                "level": 1
            }]

        return sections

    def get_parent_for_child(self, child_id: str, chunks: Dict) -> Dict:
        """
        Retrieve the parent chunk for a given child chunk.

        Args:
            child_id: ID of the child chunk
            chunks: Chunks dictionary with 'parents' and 'children'

        Returns:
            Parent chunk dictionary
        """
        # Extract parent ID from child ID
        parent_id = "_".join(child_id.split("_")[:-2])

        for parent in chunks["parents"]:
            if parent["id"] == parent_id:
                return parent

        return None
