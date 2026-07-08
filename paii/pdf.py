import logging
import re
from typing import List, Dict, Any, Optional
from pathlib import Path

from paii.utils import chunk_by_length

logger = logging.getLogger(__name__)


class PdfProcessor:
    """Extract and chunk text from PDF files with paragraph-aware chunks."""

    def __init__(
        self,
        chunk_size: int = 500,
        chunk_overlap: int = 50,
        min_chunk_chars: int = 40,
        use_ocr: bool = True,
        ocr_min_text_chars: int = 20,
        ocr_dpi: int = 300,
        ocr_processor=None,
    ):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        # Paragraphs shorter than this (headers, page numbers, stray lines)
        # get merged into a neighboring chunk instead of embedded standalone.
        self.min_chunk_chars = min_chunk_chars
        # If a page's extractable text layer is shorter than this (e.g. a
        # scanned page with only a stray watermark as real text), fall back
        # to OCR-ing a rendered image of the page instead.
        self.use_ocr = use_ocr
        self.ocr_min_text_chars = ocr_min_text_chars
        self.ocr_dpi = ocr_dpi
        self._ocr_processor = ocr_processor

    def _get_ocr_processor(self):
        if self._ocr_processor is None:
            from paii.ocr import OCRProcessor

            self._ocr_processor = OCRProcessor()
        return self._ocr_processor

    def _needs_ocr(self, text: str) -> bool:
        return self.use_ocr and len(text.strip()) < self.ocr_min_text_chars

    def _ocr_fallback(self, page, page_num: int) -> str:
        """Render a page with little/no extractable text to an image and
        OCR it. Never raises — a handful of unreadable scanned pages (or
        Tesseract not being installed) shouldn't abort the whole ingest,
        so a failure here just leaves that page's text empty."""
        try:
            import io

            from PIL import Image

            logger.info(f"Page {page_num} has no extractable text layer, running OCR")
            pix = page.get_pixmap(dpi=self.ocr_dpi)
            image = Image.open(io.BytesIO(pix.tobytes("png")))
            return self._get_ocr_processor().extract_text(image)
        except Exception as exc:
            logger.warning(f"OCR failed for page {page_num}: {exc}")
            return ""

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
            pages = []
            for page_num, page in enumerate(doc, start=1):
                text = page.get_text("text")
                if self._needs_ocr(text):
                    text = self._ocr_fallback(page, page_num) or text
                pages.append(text)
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

