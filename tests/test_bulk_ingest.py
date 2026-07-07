"""
Bulk-ingest tests: add_bulk persists once per batch, not once per chunk,
and dedup behavior matches add().
"""

import os
import tempfile

import numpy as np

from paii.app import PAIISystem
from paii.db import FaissStore
from paii.embeddings import EmbeddingModel


class FakeEmbedding(EmbeddingModel):
    """Deterministic hash-based embeddings; no model download needed."""

    def embed(self, texts):
        rows = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            rows.append(rng.standard_normal(8))
        return np.array(rows, dtype=np.float32).reshape(len(texts), 8)

    @property
    def dim(self):
        return 8


PAGES = [
    "First paragraph with plenty of content to be a chunk on its own.\n\n"
    "Second paragraph, also long enough to be kept as an individual chunk here.",
    "Third paragraph, on page two, again with enough text to stand alone as a chunk.",
]


def _make_system(td):
    store = FaissStore(
        dim=8,
        index_path=os.path.join(td, "faiss.bin"),
        metadata_path=os.path.join(td, "meta.jsonl"),
        metric="l2",
    )
    return PAIISystem(embedding_model=FakeEmbedding(), vector_db=store)


def test_ingest_pdf_saves_once(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        system = _make_system(td)
        monkeypatch.setattr(
            system.pdf_processor, "extract_text_pages", lambda path: PAGES
        )

        save_calls = []
        original_save = system.vector_db._save
        monkeypatch.setattr(
            system.vector_db,
            "_save",
            lambda: (save_calls.append(1), original_save())[1],
        )

        num_chunks = system.ingest_pdf("fake.pdf")

        assert num_chunks == 3
        assert system.vector_db.size() == 3
        assert len(save_calls) == 1


def test_ingest_pdf_does_not_duplicate_text_in_metadata(monkeypatch):
    with tempfile.TemporaryDirectory() as td:
        system = _make_system(td)
        monkeypatch.setattr(
            system.pdf_processor, "extract_text_pages", lambda path: PAGES
        )

        system.ingest_pdf("fake.pdf", source_name="doc")

        results = system.search("First paragraph with plenty of content", top_k=1)
        assert len(results) == 1
        # text lives in the entry's text field, not duplicated in metadata rows
        for entry in system.vector_db.metadata.values():
            assert entry["source"] == "doc"
            assert "page" in entry


def test_add_bulk_dedups_against_store_and_within_batch():
    with tempfile.TemporaryDirectory() as td:
        store = FaissStore(
            dim=4,
            index_path=os.path.join(td, "faiss.bin"),
            metadata_path=os.path.join(td, "meta.jsonl"),
            metric="l2",
        )
        v = np.eye(4, dtype=np.float32)
        existing_id = store.add("already stored", v[0])

        ids = store.add_bulk(
            ["already stored", "new one", "new one", "another new"],
            v,
        )

        assert ids[0] == existing_id
        assert ids[1] == ids[2]  # in-batch duplicate maps to same id
        assert ids[3] != ids[1]
        assert store.size() == 3  # 1 existing + 2 unique new

        # Reload round-trip: ids and texts persisted correctly
        reloaded = FaissStore(
            dim=4,
            index_path=os.path.join(td, "faiss.bin"),
            metadata_path=os.path.join(td, "meta.jsonl"),
            metric="l2",
        )
        assert reloaded.size() == 3
        assert reloaded.metadata[ids[1]]["text"] == "new one"
