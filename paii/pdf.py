import logging
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

from paii.utils import chunk_by_length

logger = logging.getLogger(__name__)


class PdfProcessor:
    """Extract and chunk text from PDF files with paragraph-aware chunks."""

    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, min_chunk_chars: int = 40):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Paragraphs shorter than this (headers, page numbers, stray lines)
        # get merged into a neighboring chunk instead of embedded standalone.
        self.min_chunk_chars = min_chunk_chars

    def extract_text_pages(self, pdf_path: str) -> List[str]:
        try:
            import fitz
        except ImportError:
            raise ImportError("PyMuPDF not installed. Run: pip install PyMuPDF")

        pdf_path = Path(pdf_path)
        if not pdf_path.exists():
            raise FileNotFoundError(f"PDF not found: {pdf_path}")

        logger.info(f"Extracting text from {pdf_path}")
        try:
            doc = fitz.open(str(pdf_path))
            pages = [page.get_text("text") for page in doc]
            doc.close()
            logger.info(f"Extracted text from {len(pages)} pages")
            return pages
        except Exception as e:
            logger.error(f"Failed to extract PDF: {e}")
            raise

    def chunk_page(self, text: str, page_num: int) -> List[Dict[str, Any]]:
        # Preserve paragraph separators for paragraph-aware chunking.
        if not text or not text.strip():
            return []

        # Normalize line endings but keep paragraph breaks (empty line)
        text = text.replace("\r\n", "\n").replace("\r", "\n")
        paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]

        # Merge fragments (headers, page numbers) into a neighboring paragraph
        # so they aren't embedded standalone.
        merged: List[str] = []
        pending = ""
        for p in paras:
            if pending:
                p = pending + "\n" + p
                pending = ""
            if len(p) < self.min_chunk_chars:
                if merged:
                    merged[-1] = merged[-1] + "\n" + p
                else:
                    pending = p
            else:
                merged.append(p)
        if pending:
            if merged:
                merged[-1] = merged[-1] + "\n" + pending
            else:
                merged.append(pending)  # page contains only fragments

        # Enforce the max chunk size: split oversized paragraphs.
        pieces: List[str] = []
        for p in merged:
            if len(p) > self.chunk_size:
                pieces.extend(chunk_by_length(p, self.chunk_size, self.chunk_overlap))
            else:
                pieces.append(p)

        chunks: List[Dict[str, Any]] = []
        search_from = 0
        for cid, piece in enumerate(pieces):
            # Best-effort provenance: merged/split pieces may not appear
            # verbatim in the page text, so fall back to the cursor.
            start = text.find(piece, search_from)
            if start == -1:
                start = search_from
            end = start + len(piece)
            # Overlapping sub-chunks start before the previous piece ends,
            # so only advance past the previous start.
            search_from = start + 1

            chunks.append({
                "text": piece,
                "chunk_id": cid,
                "start_char": start,
                "end_char": end,
                "page": page_num,
            })

        logger.debug(f"Chunked page {page_num} into {len(chunks)} chunks")
        return chunks

    def process(self, pdf_path: str, source_name: Optional[str] = None) -> List[Dict[str, Any]]:
        pages = self.extract_text_pages(pdf_path)

        if source_name is None:
            source_name = Path(pdf_path).name

        all_chunks: List[Dict[str, Any]] = []
        for page_idx, page_text in enumerate(pages, start=1):
            page_chunks = self.chunk_page(page_text, page_idx)
            for c in page_chunks:
                # text_hash is computed and owned by FaissStore.add()
                c["source"] = source_name
                all_chunks.append(c)

        logger.info(f"Processed {len(all_chunks)} chunks from {len(pages)} pages")
        return all_chunks


if __name__ == "__main__":
    print("PDF processor module")

