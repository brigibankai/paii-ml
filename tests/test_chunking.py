"""
Tests for chunking fixes: size enforcement in PdfProcessor.chunk_page,
overlap validation in chunk_by_length, and newline-preserving clean_text.
"""

import pytest

from paii.pdf import PdfProcessor
from paii.utils import chunk_by_length, clean_text


def test_oversized_paragraph_is_split_and_capped():
    proc = PdfProcessor(chunk_size=100, chunk_overlap=10)
    long_para = "word " * 100  # ~500 chars, single paragraph

    chunks = proc.chunk_page(long_para, page_num=3)

    assert len(chunks) > 1
    for c in chunks:
        assert len(c["text"]) <= 100
        assert c["page"] == 3
        assert "start_char" in c and "end_char" in c
    # All chunks carry distinct sequential ids
    assert [c["chunk_id"] for c in chunks] == list(range(len(chunks)))


def test_overlap_ge_chunk_size_raises_immediately():
    with pytest.raises(ValueError, match="overlap"):
        chunk_by_length("some text " * 50, chunk_size=50, overlap=50)
    with pytest.raises(ValueError, match="overlap"):
        chunk_by_length("some text " * 50, chunk_size=50, overlap=100)


def test_clean_text_preserves_paragraph_breaks():
    raw = "First   paragraph\twith  tabs.\n\nSecond paragraph.\n\n\n\n\nThird paragraph."
    cleaned = clean_text(raw)

    assert cleaned == (
        "First paragraph with tabs.\n\nSecond paragraph.\n\nThird paragraph."
    )
    # Paragraph structure survives a blank-line split
    assert len(cleaned.split("\n\n")) == 3


def test_tiny_fragments_merged_into_adjacent_chunk():
    text = (
        "Page 7\n\n"
        "CHAPTER 2\n\n"
        "This is a real paragraph with enough content to stand on its own "
        "as an embedded chunk in the index.\n\n"
        "Fig. 3\n\n"
        "Another substantial paragraph that also has enough content to be "
        "embedded on its own without being considered a fragment."
    )
    proc = PdfProcessor(chunk_size=500, chunk_overlap=50, min_chunk_chars=40)
    chunks = proc.chunk_page(text, page_num=7)

    # Fragments are absorbed, not standalone chunks
    assert all(len(c["text"]) >= 40 for c in chunks)
    joined = "\n".join(c["text"] for c in chunks)
    assert "Page 7" in joined
    assert "CHAPTER 2" in joined
    assert "Fig. 3" in joined


def test_page_of_only_fragments_still_emits_one_chunk():
    proc = PdfProcessor(chunk_size=500, chunk_overlap=50, min_chunk_chars=40)
    chunks = proc.chunk_page("Page 9\n\nFig. 1", page_num=9)
    assert len(chunks) == 1
    assert "Page 9" in chunks[0]["text"]
    assert "Fig. 1" in chunks[0]["text"]
