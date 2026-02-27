"""PDF to Markdown converter for legal research papers."""

from pathlib import Path
from typing import Dict, Optional
import re
import base64
import requests
from io import BytesIO
from PIL import Image
import fitz  # PyMuPDF
from docling.document_converter import DocumentConverter
from docling.datamodel.base_models import InputFormat
from src.utils.logger import app_logger as logger
from src.config.settings import settings
from openai import OpenAI



class PDFConverter:
    """Converts PDF documents to structured Markdown format."""

    def __init__(self):
        """Initialize the PDF converter with docling."""
        self.converter = DocumentConverter()
        logger.info("PDFConverter initialized")

    def _is_scanned_pdf(self, pdf_path: Path) -> bool:
        """
        Detect if PDF is scanned by analyzing text extraction ratio.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            True if PDF appears to be scanned or image-heavy
        """
        try:
            doc = fitz.open(pdf_path)
            total_chars = 0
            total_images = 0

            # Sample first 5 pages or all pages if fewer
            sample_pages = min(5, len(doc))

            for page_num in range(sample_pages):
                page = doc[page_num]
                text = page.get_text()
                total_chars += len(text.strip())
                total_images += len(page.get_images())

            doc.close()

            # Calculate average characters per page
            avg_chars_per_page = total_chars / sample_pages if sample_pages > 0 else 0
            avg_images_per_page = total_images / sample_pages if sample_pages > 0 else 0

            # Heuristics for scanned PDF:
            # 1. Very few characters (< 100 per page on average)
            # 2. High image count (> 1 image per page)
            is_scanned = (avg_chars_per_page < 100) or (avg_images_per_page > 1 and avg_chars_per_page < 500)

            logger.info(
                f"PDF analysis: {avg_chars_per_page:.0f} chars/page, "
                f"{avg_images_per_page:.1f} images/page, "
                f"scanned: {is_scanned}"
            )

            return is_scanned

        except Exception as e:
            logger.warning(f"Could not analyze PDF, assuming text-based: {e}")
            return False

    def _convert_with_vllm(self, pdf_path: Path) -> Dict:
        """
        Convert scanned PDF using vLLM DeepSeek OCR model.
        Uses DeepSeek's official OCR prompt and parameters.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary with markdown, metadata, structure, raw_text
        """
        logger.info(f"Converting scanned PDF with vLLM DeepSeek OCR: {pdf_path}")

        try:
            doc = fitz.open(pdf_path)
            all_text = []
            all_markdown = []

            # DeepSeek OCR uses 144 DPI (1.5x zoom in PyMuPDF terms, since default is 96 DPI)
            zoom = 144 / 96  # 1.5x zoom to get 144 DPI
            matrix = fitz.Matrix(zoom, zoom)

            client = OpenAI(
                api_key="EMPTY",
                base_url=settings.vllm_api_url,
                timeout=3600,
            )

            for page_num in range(len(doc)):
                page = doc[page_num]

                # Render page to image at 144 DPI (DeepSeek's recommended resolution)
                pix = page.get_pixmap(matrix=matrix)
                img_data = pix.tobytes("png")

                # Convert to base64
                img_base64 = base64.b64encode(img_data).decode('utf-8')

                ocr_prompt = "<|grounding|>Convert the document to markdown."
                messages = [
                    {
                        "role": "user",
                        "content": [
                            {
                                "type": "image_url",
                                "image_url": {
                                    "url": f"data:image/png;base64,{img_base64}",
                                },
                            },
                            {
                                "type": "text",
                                "text": ocr_prompt,
                            },
                        ],
                    }
                ]

                response = client.chat.completions.create(
                    model=settings.vllm_model,
                    messages=messages,
                    # max_tokens=8192,
                    temperature=0.0,
                    extra_body={
                        "skip_special_tokens": False,
                        "vllm_xargs": {
                            "ngram_size": 30,
                            "window_size": 90,
                            # whitelist: <td>, </td>
                            "whitelist_token_ids": [128821, 128822],
                            "max_workers" : "32"
                        },
                    },
                )

                # Access response directly - response is a ChatCompletion object
                page_text = response.choices[0].message.content

                all_text.append(page_text)
                all_markdown.append(f"\n\n---\n**Page {page_num + 1}**\n\n{page_text}")

                logger.info(f"OCR processed page {page_num + 1}/{len(doc)}")

            doc.close()

            # Combine all pages
            full_markdown = "\n".join(all_markdown)
            full_text = "\n\n".join(all_text)

            # Extract metadata (simplified for scanned docs)
            metadata = {
                "title": pdf_path.stem,
                "authors": [],
                "year": None,
                "source": "DeepSeek OCR (vLLM)",
                "doi": None,
                "filename": pdf_path.name,
                "num_pages": len(all_text)
            }

            # Extract structure from markdown
            structure = self._extract_structure_from_markdown(full_markdown)

            logger.info(f"Successfully converted {pdf_path.name} with DeepSeek OCR")

            return {
                "markdown": full_markdown,
                "metadata": metadata,
                "structure": structure,
                "raw_text": full_text,
                "source_file": str(pdf_path)
            }

        except Exception as e:
            logger.error(f"vLLM OCR conversion failed: {e}")
            logger.error(f"Error type: {type(e).__name__}")
            import traceback
            logger.error(f"Traceback: {traceback.format_exc()}")
            raise

    def _extract_structure_from_markdown(self, markdown: str) -> list:
        """Extract section hierarchy from markdown text."""
        sections = []
        lines = markdown.split('\n')

        for line in lines:
            if line.startswith('#'):
                level = 0
                for char in line:
                    if char == '#':
                        level += 1
                    else:
                        break

                title = line.lstrip('#').strip()
                if title:
                    section = {
                        "level": level,
                        "title": title,
                        "page": None,
                        "type": self._classify_section(title)
                    }
                    sections.append(section)

        return sections

    def convert(self, pdf_path: str | Path) -> Dict:
        """
        Convert PDF to structured markdown with metadata.
        Automatically detects scanned PDFs and routes to vLLM OCR or Docling.

        Args:
            pdf_path: Path to the PDF file

        Returns:
            Dictionary containing:
                - markdown: Full markdown text
                - metadata: Document metadata (title, authors, etc.)
                - structure: Section hierarchy
                - raw_text: Plain text without formatting
        """
        pdf_path = Path(pdf_path)

        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Converting PDF: {pdf_path}")

        try:
            # Check if we should use vLLM for scanned PDFs
            if settings.use_vllm_for_scanned_pdfs and self._is_scanned_pdf(pdf_path):
                logger.info(f"PDF detected as scanned, using vLLM OCR")
                return self._convert_with_vllm(pdf_path)

            # Use Docling for text-based PDFs
            logger.info(f"PDF detected as text-based, using Docling")
            result = self.converter.convert(str(pdf_path))

            # Extract markdown
            markdown = result.document.export_to_markdown()

            # Extract metadata
            metadata = self._extract_metadata(result, pdf_path)

            # Extract structure
            structure = self._extract_structure(result)

            # Get plain text
            raw_text = result.document.export_to_text()

            logger.info(f"Successfully converted {pdf_path.name} with Docling")

            return {
                "markdown": markdown,
                "metadata": metadata,
                "structure": structure,
                "raw_text": raw_text,
                "source_file": str(pdf_path)
            }

        except Exception as e:
            logger.error(f"Failed to convert {pdf_path}: {str(e)}")
            raise

    def _extract_metadata(self, result, pdf_path: Path) -> Dict:
        """Extract document metadata."""
        doc_metadata = result.document.metadata if hasattr(result.document, 'metadata') else {}

        # Try to extract title from first heading or use filename
        title = doc_metadata.get("title") or self._extract_title_from_content(result) or pdf_path.stem

        # Extract authors if available
        authors = doc_metadata.get("authors", [])
        if isinstance(authors, str):
            authors = [a.strip() for a in authors.split(",")]

        metadata = {
            "title": title,
            "authors": authors,
            "year": doc_metadata.get("year"),
            "source": doc_metadata.get("source"),
            "doi": doc_metadata.get("doi"),
            "filename": pdf_path.name,
            "num_pages": doc_metadata.get("num_pages", 0)
        }

        return metadata

    def _extract_title_from_content(self, result) -> Optional[str]:
        """Try to extract title from document content."""
        try:
            # Try to get title from markdown headings
            markdown = result.document.export_to_markdown()
            lines = markdown.split('\n')
            for line in lines:
                if line.startswith('# '):
                    return line[2:].strip()
            return None
        except:
            return None

    def _extract_structure(self, result) -> list:
        """
        Extract document section hierarchy from markdown.

        Returns list of sections with:
            - level: Heading level (1-6)
            - title: Section title
            - page: Page number (if available)
            - type: Classified section type
        """
        sections = []

        try:
            # Extract from markdown since Docling API changed
            markdown = result.document.export_to_markdown()
            lines = markdown.split('\n')

            for line in lines:
                # Check for markdown headings
                if line.startswith('#'):
                    # Count the number of '#' to get level
                    level = 0
                    for char in line:
                        if char == '#':
                            level += 1
                        else:
                            break

                    title = line.lstrip('#').strip()
                    if title:  # Only add non-empty titles
                        section = {
                            "level": level,
                            "title": title,
                            "page": None,  # Docling doesn't provide page in markdown
                            "type": self._classify_section(title)
                        }
                        sections.append(section)

        except Exception as e:
            logger.warning(f"Could not extract structure: {e}")

        return sections

    def _classify_section(self, title: str) -> str:
        """
        Classify section type based on title for legal documents.

        Returns section type: abstract, introduction, methodology, analysis,
                             findings, conclusion, references, or other
        """
        title_lower = title.lower()

        patterns = {
            "abstract": r"\babstract\b|\bsummary\b",
            "introduction": r"\bintroduction\b|\bbackground\b|\boverview\b",
            "methodology": r"\bmethodology\b|\bmethod(s)?\b|\bapproach\b|\bresearch design\b",
            "literature_review": r"\bliterature review\b|\brelated work\b|\bprior research\b",
            "analysis": r"\banalysis\b|\blegal analysis\b|\bcase analysis\b|\bexamination\b",
            "findings": r"\bfinding(s)?\b|\bresult(s)?\b|\bconclusion(s)?\b|\bholding\b",
            "discussion": r"\bdiscussion\b|\bimplication(s)?\b|\binterpretation\b",
            "conclusion": r"\bconclusion(s)?\b|\bfinal (thought|remark)s?\b|\bsummary\b",
            "references": r"\breference(s)?\b|\bbibliography\b|\bworks cited\b|\bcitations?\b",
            "case_law": r"\bcase law\b|\bprecedent(s)?\b|\bjudicial decisions?\b",
            "statutory": r"\bstatut(e|ory)\b|\blegislation\b|\bregulation(s)?\b"
        }

        for section_type, pattern in patterns.items():
            if re.search(pattern, title_lower):
                return section_type

        return "other"

    def batch_convert(self, pdf_dir: str | Path, output_dir: Optional[str | Path] = None) -> list:
        """
        Convert multiple PDFs in a directory.

        Args:
            pdf_dir: Directory containing PDFs
            output_dir: Optional directory to save markdown files

        Returns:
            List of conversion results
        """
        pdf_dir = Path(pdf_dir)
        output_dir = Path(output_dir) if output_dir else settings.processed_dir

        output_dir.mkdir(parents=True, exist_ok=True)

        results = []
        pdf_files = list(pdf_dir.glob("*.pdf"))

        logger.info(f"Found {len(pdf_files)} PDF files to convert")

        for pdf_file in pdf_files:
            try:
                result = self.convert(pdf_file)

                # Save markdown if output directory specified
                if output_dir:
                    md_file = output_dir / f"{pdf_file.stem}.md"
                    md_file.write_text(result["markdown"], encoding="utf-8")
                    logger.info(f"Saved markdown to {md_file}")

                results.append(result)

            except Exception as e:
                logger.error(f"Failed to convert {pdf_file.name}: {e}")
                continue

        logger.info(f"Successfully converted {len(results)}/{len(pdf_files)} files")
        return results
