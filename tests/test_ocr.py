"""
Tests for OCR support. The pdf.py/app.py integration tests use fake OCR
processors (dependency-injected, same pattern as FakeEmbedding elsewhere)
so the suite doesn't require Tesseract to be installed to pass.

OCRProcessor itself gets one real, non-mocked round-trip test against
actual Tesseract, skipped automatically if the binary isn't available.
"""

import io
import os
import shutil
import tempfile

import numpy as np
import pytest
from PIL import Image

from paii.pdf import PdfProcessor


class FakeOCRProcessor:
    def __init__(self, text: str):
        self.text = text
        self.calls = 0

    def extract_text(self, image):
        self.calls += 1
        return self.text

    def extract_text_from_path(self, image_path):
        self.calls += 1
        return self.text


class FakePixmap:
    """Stands in for a fitz Pixmap: produces real PNG bytes so PIL can
    actually open them, without needing a real fitz Page/Document."""

    def tobytes(self, fmt):
        img = Image.new("RGB", (10, 10), color="white")
        buf = io.BytesIO()
        img.save(buf, format="PNG")
        return buf.getvalue()


class FakePage:
    def get_pixmap(self, dpi):
        return FakePixmap()


# --- PdfProcessor._needs_ocr: pure logic, no mocking needed ---


def test_needs_ocr_true_for_empty_text():
    proc = PdfProcessor()
    assert proc._needs_ocr("") is True


def test_needs_ocr_true_for_near_empty_text():
    proc = PdfProcessor(ocr_min_text_chars=20)
    assert proc._needs_ocr("pg 3") is True  # a stray page number, not real content


def test_needs_ocr_false_for_normal_page_text():
    proc = PdfProcessor()
    assert proc._needs_ocr("A" * 100) is False


def test_needs_ocr_false_when_use_ocr_disabled():
    proc = PdfProcessor(use_ocr=False)
    assert proc._needs_ocr("") is False


# --- PdfProcessor._ocr_fallback: uses an injected fake OCR processor ---


def test_ocr_fallback_uses_injected_ocr_processor():
    fake_ocr = FakeOCRProcessor(text="recognized text")
    proc = PdfProcessor(ocr_processor=fake_ocr)

    result = proc._ocr_fallback(FakePage(), page_num=1)

    assert result == "recognized text"
    assert fake_ocr.calls == 1


def test_ocr_fallback_returns_empty_string_on_failure_instead_of_raising():
    class BrokenOCRProcessor:
        def extract_text(self, image):
            raise RuntimeError("tesseract not installed")

    proc = PdfProcessor(ocr_processor=BrokenOCRProcessor())

    result = proc._ocr_fallback(FakePage(), page_num=1)

    assert result == ""  # never raises, page is just skipped


# --- PAIISystem.ingest_image: full pipeline with fakes ---


def test_ingest_image_end_to_end_with_fakes():
    from paii.app import PAIISystem
    from paii.db import FaissStore
    from paii.embeddings import EmbeddingModel

    class FakeEmbedding(EmbeddingModel):
        def embed(self, texts):
            rows = [np.random.default_rng(abs(hash(t)) % (2**32)).standard_normal(8) for t in texts]
            return np.array(rows, dtype=np.float32).reshape(len(texts), 8)

        @property
        def dim(self):
            return 8

    with tempfile.TemporaryDirectory() as td:
        store = FaissStore(
            dim=8,
            index_path=os.path.join(td, "faiss.bin"),
            metadata_path=os.path.join(td, "meta.jsonl"),
            metric="l2",
        )
        fake_ocr = FakeOCRProcessor(text="A paragraph long enough to clear the fragment threshold on its own.")
        system = PAIISystem(embedding_model=FakeEmbedding(), vector_db=store, ocr_processor=fake_ocr)

        # image doesn't need to exist — extract_text_from_path is faked
        num_chunks = system.ingest_image("fake_receipt.png")

        assert num_chunks == 1
        assert fake_ocr.calls == 1
        entry = next(iter(system.vector_db.metadata.values()))
        assert entry["source"] == "fake_receipt.png"
        assert entry["text"] == "A paragraph long enough to clear the fragment threshold on its own."


# --- OCRProcessor: one real round trip against actual Tesseract ---

_TESSERACT_AVAILABLE = shutil.which("tesseract") is not None


@pytest.mark.skipif(not _TESSERACT_AVAILABLE, reason="Tesseract binary not installed")
def test_ocr_processor_real_round_trip(tmp_path):
    from paii.ocr import OCRProcessor

    img = Image.new("RGB", (400, 100), color="white")
    from PIL import ImageDraw

    draw = ImageDraw.Draw(img)
    draw.text((10, 30), "TESSERACT WORKS", fill="black")
    image_path = tmp_path / "test.png"
    img.save(image_path)

    proc = OCRProcessor()
    text = proc.extract_text_from_path(str(image_path))

    assert "TESSERACT" in text.upper()
