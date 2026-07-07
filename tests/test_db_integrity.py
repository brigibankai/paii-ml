"""
Data-integrity tests for FaissStore: reload id mapping, dimension
validation, non-IDMap2 index rejection, and add_with_ids error propagation.
"""

import os
import tempfile

import faiss
import numpy as np
import pytest

from paii.db import FaissStore


def _paths(td):
    return os.path.join(td, "faiss.bin"), os.path.join(td, "meta.jsonl")


def test_reload_preserves_id_to_text_mapping():
    with tempfile.TemporaryDirectory() as td:
        index_path, meta_path = _paths(td)

        store = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")
        vecs = {
            "alpha": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
            "beta": np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32),
            "gamma": np.array([0.0, 0.0, 1.0, 0.0], dtype=np.float32),
        }
        for text, vec in vecs.items():
            store.add(text, vec)

        reloaded = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")
        assert reloaded.size() == 3

        for text, vec in vecs.items():
            results = reloaded.search(vec, top_k=1)
            assert results[0].text == text


def test_load_rejects_wrong_dimension():
    with tempfile.TemporaryDirectory() as td:
        index_path, meta_path = _paths(td)

        store = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")
        store.add("hello", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        with pytest.raises(ValueError, match="dimension"):
            FaissStore(dim=8, index_path=index_path, metadata_path=meta_path, metric="l2")


def test_load_rejects_non_idmap2_index():
    with tempfile.TemporaryDirectory() as td:
        index_path, meta_path = _paths(td)

        # Write a bare flat index (not IndexIDMap2) to disk.
        flat = faiss.IndexFlatL2(4)
        flat.add(np.array([[1.0, 0.0, 0.0, 0.0]], dtype=np.float32))
        faiss.write_index(flat, index_path)

        with pytest.raises(TypeError, match="IndexIDMap2"):
            FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")


def test_add_with_ids_failure_raises_instead_of_falling_back():
    with tempfile.TemporaryDirectory() as td:
        index_path, meta_path = _paths(td)

        store = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")

        # Swap in an index whose add_with_ids always fails, like a raw
        # flat index would at call time. add() must propagate the error
        # rather than silently calling index.add().
        class BrokenIndex:
            ntotal = 0

            def add_with_ids(self, vecs, ids):
                raise RuntimeError("add_with_ids not supported")

            def add(self, vecs):
                raise AssertionError("silent fallback to index.add() must not happen")

        store.index = BrokenIndex()
        with pytest.raises(RuntimeError, match="add_with_ids not supported"):
            store.add("hello", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))

        # Nothing should have been recorded for the failed add.
        assert store.metadata == {}
        assert store.next_id == 0
