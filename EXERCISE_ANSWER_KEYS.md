# Exercise Answer-Key Tests

Companion to `CODE_WALKTHROUGH.md` section 6. Each block below is a real
pytest test for one of the five exercises — but none of them are wired
into `tests/` yet, on purpose. If I dropped them straight into `tests/`
today, `pytest tests/ -q` would immediately show failures/errors for
features that don't exist yet (`chunk_by_sentences`, `PAIISystem.ask`,
`FaissStore.delete`, the `min_score` argument), which defeats the "run
pytest before and after, if both are green you didn't break anything"
safety net the walkthrough tells you to rely on.

**How to use this file:** pick an exercise, copy its code block into a new
file under `tests/` (e.g. `tests/test_exercise_2.py`), run it, watch it
fail (`red`), then write the implementation in the actual `paii/` source
file until it passes (`green`). This is the same red/green loop
professional test-driven development uses — you're not missing a step by
starting from a failing test, that's the point.

Once an exercise is done, feel free to fold its test into the matching
existing file (`tests/test_utils.py`, `tests/test_db_integrity.py`, etc.)
instead of leaving it as a separate one-off file.

---

## Exercise 1 — fix `config.PROJECT_ROOT`

No real test needed here — it's a one-line bug, and the fastest feedback
loop is the command from the walkthrough:

```bash
python -c "from paii import config; print(config.DATA_DIR)"
```

But if you want a regression test so this never silently breaks again,
this is a reasonable one to add straight to `tests/` immediately (it tests
current, already-existing code, so it belongs in the live suite as soon as
you fix the bug — not something to hold back):

```python
"""tests/test_config.py"""

from pathlib import Path

import paii.config as config


def test_data_dir_is_inside_the_repo():
    # tests/test_config.py -> tests/ -> repo root
    repo_root = Path(__file__).resolve().parent.parent
    assert config.DATA_DIR == repo_root / "data"
```

---

## Exercise 2 — `min_score` filter on `PAIISystem.search()`

Goal: `system.search(query, top_k=5, min_score=0.8)` should drop any
result whose score is below `0.8` before returning.

```python
"""tests/test_exercise_2.py"""

import os
import tempfile

import numpy as np

from paii.app import PAIISystem
from paii.db import FaissStore
from paii.embeddings import EmbeddingModel


class FixedEmbedding(EmbeddingModel):
    """Hand-picked vectors so we know exactly how close things are."""

    VECTORS = {
        "close match": np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32),
        "query": np.array([0.9, 0.1, 0.0, 0.0], dtype=np.float32),
        "far off": np.array([0.0, 0.0, 0.0, 1.0], dtype=np.float32),
    }

    def embed(self, texts):
        return np.array([self.VECTORS[t] for t in texts], dtype=np.float32)

    @property
    def dim(self):
        return 4


def test_min_score_filters_out_distant_results():
    with tempfile.TemporaryDirectory() as td:
        store = FaissStore(
            dim=4,
            index_path=os.path.join(td, "faiss.bin"),
            metadata_path=os.path.join(td, "meta.jsonl"),
            metric="cosine",
        )
        system = PAIISystem(embedding_model=FixedEmbedding(), vector_db=store)
        system.add("close match")
        system.add("far off")

        # No floor: both results come back.
        assert len(system.search("query", top_k=5)) == 2

        # High floor: only the close match survives.
        results = system.search("query", top_k=5, min_score=0.8)
        assert len(results) == 1
        assert results[0].text == "close match"
```

Hint: this only requires changes in `app.py`'s `search()` — filter the
list `db.py`'s `search()` already returns, no need to touch `db.py` at
all.

---

## Exercise 3 — `chunk_by_sentences()` in `utils.py`

Goal: split on sentence-ending punctuation (`.`, `!`, `?`) instead of raw
character counts, while still respecting a `max_chunk_size` ceiling.

```python
"""tests/test_exercise_3.py"""

from paii.utils import chunk_by_sentences


def test_splits_on_sentence_boundaries_not_mid_word():
    text = (
        "This is sentence one. This is sentence two! Is this sentence three? "
        "Yes, this is the fourth and final sentence."
    )
    chunks = chunk_by_sentences(text, max_chunk_size=60)

    assert len(chunks) > 1
    # No chunk (except possibly the last) should end mid-word.
    for c in chunks[:-1]:
        assert c.rstrip()[-1] in ".!?"
    # Nothing got dropped.
    joined = " ".join(chunks)
    assert "sentence one" in joined
    assert "final sentence" in joined


def test_single_short_sentence_returns_one_chunk():
    chunks = chunk_by_sentences("Just one sentence.", max_chunk_size=500)
    assert chunks == ["Just one sentence."]
```

Hint: `re.split(r'(?<=[.!?])\s+', text)` splits on whitespace that comes
right after sentence-ending punctuation, using a **lookbehind** — a regex
feature that checks what precedes a position without consuming it. Then
group consecutive sentences together the same way `chunk_by_paragraphs`
already does, respecting `max_chunk_size`.

---

## Exercise 4 — wire `llm.py` into `app.py` via `PAIISystem.ask()`

Goal: `system.ask(query, top_k=3)` should call `search()`, build a prompt
that includes the retrieved chunk text, pass it to an `LLMModel.generate()`
call, and return the generated answer.

```python
"""tests/test_exercise_4.py"""

import os
import tempfile

import numpy as np

from paii.app import PAIISystem
from paii.db import FaissStore
from paii.embeddings import EmbeddingModel
from paii.llm import LLMModel


class FakeEmbedding(EmbeddingModel):
    def embed(self, texts):
        rows = []
        for text in texts:
            rng = np.random.default_rng(abs(hash(text)) % (2**32))
            rows.append(rng.standard_normal(8))
        return np.array(rows, dtype=np.float32).reshape(len(texts), 8)

    @property
    def dim(self):
        return 8


class RecordingLLM(LLMModel):
    """Fake LLM that just records the prompt it was given."""

    def __init__(self):
        self.last_prompt = None

    def generate(self, prompt, max_tokens=256, temperature=0.0):
        self.last_prompt = prompt
        return "a generated answer"


def test_ask_includes_retrieved_context_in_the_prompt():
    with tempfile.TemporaryDirectory() as td:
        store = FaissStore(
            dim=8,
            index_path=os.path.join(td, "faiss.bin"),
            metadata_path=os.path.join(td, "meta.jsonl"),
            metric="l2",
        )
        llm = RecordingLLM()
        system = PAIISystem(embedding_model=FakeEmbedding(), vector_db=store, llm_model=llm)

        system.add("Paris is the capital of France.")
        system.add("The Eiffel Tower is in Paris.")

        answer = system.ask("What is the capital of France?", top_k=2)

        assert answer == "a generated answer"
        assert "Paris is the capital of France." in llm.last_prompt
```

Hint: this requires `PAIISystem.__init__` to accept an optional
`llm_model: Optional[LLMModel] = None` parameter (same "accept a real
one, or None" pattern the walkthrough calls out for `embedding_model` and
`vector_db`), stored as `self.llm_model`. `ask()` itself is a thin method:
call `self.search(query, top_k)`, join the `.text` of each result into a
prompt string, call `self.llm_model.generate(prompt)`, return the result.

---

## Exercise 5 — `FaissStore.delete(entry_id)`

Goal: remove both the vector and its metadata for a given id, so it
disappears from search results and doesn't resurface after a reload.

```python
"""tests/test_exercise_5.py"""

import os
import tempfile

import numpy as np
import pytest

from paii.db import FaissStore


def test_delete_removes_vector_and_metadata():
    with tempfile.TemporaryDirectory() as td:
        index_path = os.path.join(td, "faiss.bin")
        meta_path = os.path.join(td, "meta.jsonl")

        store = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")
        store.add("keep me", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        drop_id = store.add("drop me", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))

        store.delete(drop_id)

        assert store.size() == 1
        assert drop_id not in store.metadata

        results = store.search(np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32), top_k=5)
        assert all(r.text != "drop me" for r in results)


def test_delete_persists_across_reload():
    with tempfile.TemporaryDirectory() as td:
        index_path = os.path.join(td, "faiss.bin")
        meta_path = os.path.join(td, "meta.jsonl")

        store = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")
        keep_id = store.add("keep me", np.array([1.0, 0.0, 0.0, 0.0], dtype=np.float32))
        drop_id = store.add("drop me", np.array([0.0, 1.0, 0.0, 0.0], dtype=np.float32))
        store.delete(drop_id)

        reloaded = FaissStore(dim=4, index_path=index_path, metadata_path=meta_path, metric="l2")
        assert reloaded.size() == 1
        assert drop_id not in reloaded.metadata
        assert reloaded.metadata[keep_id]["text"] == "keep me"


def test_deleting_unknown_id_raises():
    with tempfile.TemporaryDirectory() as td:
        store = FaissStore(
            dim=4,
            index_path=os.path.join(td, "faiss.bin"),
            metadata_path=os.path.join(td, "meta.jsonl"),
            metric="l2",
        )
        with pytest.raises(KeyError):
            store.delete(999)
```

Hint: FAISS's `IndexIDMap2` has a `remove_ids(np.array([id], dtype=np.int64))`
method. You'll also need to `del self.metadata[entry_id]` and
`del self._hash_to_id[entry_hash_for_that_entry]` — look at how `add()`
populates both of those to see what has to come back out in `delete()`.
Decide deliberately whether `delete()` calls `self._save()` itself (matching
`add()`) or leaves that to the caller — and write a comment explaining
whichever you pick, since it's not obvious from the method name alone.
