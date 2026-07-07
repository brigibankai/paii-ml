"""
FAISS vector database wrapper with atomic saves and JSONL metadata.

Uses IndexIDMap2 for stable id mapping and supports L2 or cosine (via
normalization + IndexFlatIP). Metadata entries include a `text_hash` for
duplicate detection and are written deterministically.
"""

import faiss
import numpy as np
import json
import os
import logging
from pathlib import Path
from typing import List, Optional, Dict, Any
from dataclasses import dataclass
from datetime import datetime, timezone
import hashlib

from paii.utils import ensure_2d_float32, score_from_distance, normalize_vectors

logger = logging.getLogger(__name__)


@dataclass
class SearchResult:
    text: str
    score: float
    metadata: Dict[str, Any]


class FaissStore:
    def __init__(self, dim: int = 384, index_path: str = "data/faiss_index.bin", metadata_path: str = "data/text_data.jsonl", metric: str = "l2"):
        self.dim = dim
        self.index_path = Path(index_path)
        self.metadata_path = Path(metadata_path)
        self.metric = metric
        self.next_id = 0

        self.index_path.parent.mkdir(parents=True, exist_ok=True)
        self.metadata_path.parent.mkdir(parents=True, exist_ok=True)

        base = faiss.IndexFlatIP(self.dim) if self.metric == "cosine" else faiss.IndexFlatL2(self.dim)
        self.index = faiss.IndexIDMap2(base)

        self.metadata: Dict[int, Dict[str, Any]] = {}
        self._hash_to_id: Dict[str, int] = {}
        self._load()

    def _validate_loaded_index(self, loaded) -> None:
        if not isinstance(loaded, faiss.IndexIDMap2):
            raise TypeError(
                f"Index at {self.index_path} is {type(loaded).__name__}, not IndexIDMap2. "
                f"Wrapping it would desync FAISS ids from metadata ids. "
                f"The index needs to be rebuilt from source documents."
            )
        if loaded.d != self.dim:
            raise ValueError(
                f"Index at {self.index_path} has dimension {loaded.d} but store expects {self.dim}. "
                f"Check which embedding provider built the existing index."
            )

    def _load(self):
        if self.index_path.exists():
            try:
                loaded = faiss.read_index(str(self.index_path))
            except Exception as e:
                logger.warning(f"Failed to read FAISS index: {e}. Starting fresh.")
                loaded = None
            if loaded is not None:
                self._validate_loaded_index(loaded)
                self.index = loaded
                logger.info(f"Loaded FAISS index from {self.index_path}")
        if self.metadata_path.exists():
            try:
                with open(self.metadata_path, "r") as f:
                    for line_num, line in enumerate(f, 1):
                        try:
                            entry = json.loads(line.strip())
                            entry_id = entry.get("id")
                            if entry_id is not None:
                                self.metadata[int(entry_id)] = entry
                                self.next_id = max(self.next_id, int(entry_id) + 1)
                                entry_hash = entry.get("text_hash")
                                if entry_hash is not None:
                                    self._hash_to_id[entry_hash] = int(entry_id)
                        except json.JSONDecodeError as je:
                            logger.warning(f"Skipping malformed JSON at line {line_num}: {je}")
                logger.info(f"Loaded {len(self.metadata)} metadata entries from {self.metadata_path}")
            except Exception as e:
                logger.warning(f"Failed to load metadata: {e}. Starting fresh.")

    def _save(self):
        # Metadata is written first. If the index write then fails, the extra
        # metadata row is inert (no vector, so search never returns it) but its
        # id stays reserved via next_id. Index-first would leave an orphan
        # vector whose id could be re-assigned on reload, desyncing ids.
        try:
            temp_metadata = str(self.metadata_path) + ".tmp"
            with open(temp_metadata, "w") as f:
                for _id, entry in sorted(self.metadata.items()):
                    f.write(json.dumps(entry) + "\n")
            os.replace(temp_metadata, str(self.metadata_path))
        except Exception as e:
            logger.error(f"Failed to save metadata: {e}")
            raise

        try:
            temp_index = str(self.index_path) + ".tmp"
            faiss.write_index(self.index, temp_index)
            os.replace(temp_index, str(self.index_path))
        except Exception as e:
            logger.error(f"Failed to save FAISS index: {e}")
            raise

    def add(self, text: str, vector: np.ndarray, metadata: Optional[Dict[str, Any]] = None) -> int:
        vec = ensure_2d_float32(vector)
        if vec.shape[1] != self.dim:
            raise ValueError(f"Vector dimension {vec.shape[1]} does not match store dim {self.dim}")

        text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
        if text_hash in self._hash_to_id:
            logger.warning("Duplicate text detected via hash. Skipping.")
            return self._hash_to_id[text_hash]

        entry_id = self.next_id
        ids = np.array([entry_id], dtype=np.int64)

        vec_to_add = vec
        if self.metric == "cosine":
            vec_to_add = normalize_vectors(vec)

        self.index.add_with_ids(vec_to_add, ids)

        self.next_id += 1

        entry_metadata = metadata.copy() if metadata else {}
        entry_metadata.update({
            "id": entry_id,
            "text": text,
            "text_hash": text_hash,
            "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
        })
        self.metadata[entry_id] = entry_metadata
        self._hash_to_id[text_hash] = entry_id

        self._save()
        logger.info(f"Added entry {entry_id}: {text[:50]}...")
        return entry_id

    def add_bulk(
        self,
        texts: List[str],
        vectors: np.ndarray,
        metadata_list: Optional[List[Optional[Dict[str, Any]]]] = None,
    ) -> List[int]:
        """
        Add many entries at once, persisting to disk exactly once at the end.

        Same dedup-by-hash behavior as add(): duplicates (against the store
        or earlier items in the batch) return the existing id.
        """
        vecs = ensure_2d_float32(vectors)
        if vecs.shape[0] != len(texts):
            raise ValueError(f"Got {len(texts)} texts but {vecs.shape[0]} vectors")
        if vecs.shape[1] != self.dim:
            raise ValueError(f"Vector dimension {vecs.shape[1]} does not match store dim {self.dim}")
        if metadata_list is None:
            metadata_list = [None] * len(texts)
        if len(metadata_list) != len(texts):
            raise ValueError(f"Got {len(texts)} texts but {len(metadata_list)} metadata entries")

        if self.metric == "cosine":
            vecs = normalize_vectors(vecs)

        ids: List[int] = []
        new_rows: List[int] = []
        new_entries: Dict[int, Dict[str, Any]] = {}
        batch_hash_to_id: Dict[str, int] = {}
        next_id = self.next_id

        for row, (text, metadata) in enumerate(zip(texts, metadata_list)):
            text_hash = hashlib.sha256(text.encode("utf-8")).hexdigest()
            existing = self._hash_to_id.get(text_hash, batch_hash_to_id.get(text_hash))
            if existing is not None:
                logger.warning("Duplicate text detected via hash. Skipping.")
                ids.append(existing)
                continue

            entry_id = next_id
            next_id += 1
            entry_metadata = metadata.copy() if metadata else {}
            entry_metadata.update({
                "id": entry_id,
                "text": text,
                "text_hash": text_hash,
                "created_at": datetime.now(timezone.utc).isoformat().replace("+00:00", "Z"),
            })
            new_entries[entry_id] = entry_metadata
            batch_hash_to_id[text_hash] = entry_id
            new_rows.append(row)
            ids.append(entry_id)

        if new_rows:
            new_ids = np.array([ids[r] for r in new_rows], dtype=np.int64)
            self.index.add_with_ids(vecs[new_rows], new_ids)
            self.metadata.update(new_entries)
            self._hash_to_id.update(batch_hash_to_id)
            self.next_id = next_id
            self._save()
            logger.info(f"Added {len(new_rows)} entries in bulk ({len(texts) - len(new_rows)} duplicates skipped)")

        return ids

    def search(self, query_vector: np.ndarray, top_k: int = 3) -> List[SearchResult]:
        qvec = ensure_2d_float32(query_vector)
        if qvec.shape[1] != self.dim:
            raise ValueError(f"Query vector dimension {qvec.shape[1]} does not match store dim {self.dim}")

        if self.index.ntotal == 0:
            logger.warning("Search on empty index")
            return []

        top_k = min(top_k, self.index.ntotal)

        if self.metric == "cosine":
            qvec = normalize_vectors(qvec)

        distances, indices = self.index.search(qvec, top_k)

        results: List[SearchResult] = []
        for idx, distance in zip(indices[0], distances[0]):
            if idx >= 0 and int(idx) in self.metadata:
                entry = self.metadata[int(idx)]
                score = score_from_distance(distance, metric=self.metric)
                result = SearchResult(
                    text=entry["text"],
                    score=score,
                    metadata={k: v for k, v in entry.items() if k not in ["id", "text", "created_at"]},
                )
                results.append(result)

        results.sort(key=lambda x: x.score, reverse=True)
        logger.info(f"Search returned {len(results)} results")
        return results

    def clear(self):
        logger.warning("Clearing entire store")
        if self.metric == "cosine":
            base = faiss.IndexFlatIP(self.dim)
        else:
            base = faiss.IndexFlatL2(self.dim)
        self.index = faiss.IndexIDMap2(base)
        self.metadata.clear()
        self._hash_to_id.clear()
        self.next_id = 0
        self._save()

    def size(self) -> int:
        return self.index.ntotal
