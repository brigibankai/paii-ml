# PAII Code Walkthrough

A guided tour of this repo, written for you to read start to finish (or jump
around with Cmd+F). Goal: by the end you should be able to open any file in
`paii/` and know roughly what it's for, follow a piece of data through the
system, and make small edits without feeling lost.

Keep this file open next to the actual `.py` files. When I say "open
`paii/db.py`", actually open it.

---

## 1. The 30-second mental model

This project is a **RAG system** (Retrieval-Augmented Generation) minus the
"Generation" part for now — really it's just the **R**: retrieval. It answers
one question: *"given some query text, which stored passages are most
similar to it?"*

Three ideas, which you said you already have fragments of:

- **Embeddings** — a model turns text into a list of numbers (a vector),
  positioned so that similar meanings end up as nearby points in space.
  "The cat sat on the mat" and "A feline rested on the rug" land close
  together even though they share almost no words.
- **Vector indexing** — once everything is a point in space, "find similar
  text" becomes "find nearby points." FAISS (Facebook AI Similarity Search)
  is a library that does that search fast, even over millions of points.
- **Chunking** — you can't embed a whole PDF as one vector and expect it to
  be useful (too much meaning gets averaged away). So documents get split
  into small chunks first, each chunk gets its own vector.

Everything in `paii/` exists to wire those three ideas together and persist
the result to disk.

```
   PDF file
      |
      v
 [pdf.py]        extract text per page, split into chunks
      |
      v
 [embeddings.py]  turn each chunk of text into a vector (list of floats)
      |
      v
 [db.py]          store the vector in FAISS + store the text/metadata in a
      |           JSONL file, keeping their IDs in sync
      v
  data/faiss_index.bin  +  data/text_data.jsonl

      ... later, at search time ...

  query text
      |
      v
 [embeddings.py]  turn the query into a vector too (same model!)
      |
      v
 [db.py]          ask FAISS "which stored vectors are closest to this one?"
      |           then look up the matching text/metadata by ID
      v
  ranked list of SearchResult(text, score, metadata)
```

`app.py` is the conductor that calls these pieces in order. `cli.py` is a
thin skin on top of `app.py` so you can drive it from a terminal.

---

## 2. The file map

```
paii/
  config.py       constants + paths, reads a couple of env vars
  utils.py        small stateless helper functions (chunking, cleaning, math)
  pdf.py          PdfProcessor: PDF -> list of chunk dicts
  embeddings.py   EmbeddingModel classes: text -> vectors
  db.py           FaissStore: the actual vector database wrapper
  app.py          PAIISystem: wires embeddings + db + pdf together
  cli.py          command-line interface (`python -m paii.cli ...`)
  llm.py          optional text-generation adapters (not wired into app.py yet)
  __init__.py     re-exports the "public" names of the package
```

Notice the dependency direction: `cli.py` depends on `app.py`, `app.py`
depends on `embeddings.py` + `db.py` + `pdf.py`, and those depend on
`utils.py`. Nothing in `utils.py` imports anything else in the package —
it's the bottom of the pyramid. This is a healthy shape: low-level, reusable
code has no opinions about what the app does with it; high-level code
(`app.py`) is the only place that knows the *order* things should happen in.

If you're ever unsure where to make a change, ask: "is this a generic
building block (`utils.py`), a piece of infrastructure that owns state on
disk (`db.py`), or a decision about workflow ordering (`app.py`)?" That
tells you which file it belongs in.

---

## 3. Follow one sentence through the whole system

This is the part that answers "where does the data go." Let's trace what
happens when you run:

```bash
python -m paii.cli pdf archive/example.pdf --source "my_doc"
```

**Step 1 — `cli.py: main()`**
Argparse parses `pdf archive/example.pdf --source my_doc` into
`args.command = "pdf"`, `args.path = "archive/example.pdf"`,
`args.source = "my_doc"`. It builds a `PAIISystem` (more on that in a
second) and calls:

```python
num_chunks = system.ingest_pdf(args.path, source_name=args.source)
```

**Step 2 — `app.py: PAIISystem.__init__()`**
Before `ingest_pdf` can even run, the constructor already did three things:
- created an `EmbeddingModel` (local SentenceTransformer by default)
- created a `FaissStore` (which on construction *loads whatever was already
  saved to disk* — see step 6)
- created a `PdfProcessor` with the chunk size/overlap from `config.py`

**Step 3 — `app.py: PAIISystem.ingest_pdf()`**
```python
chunks = self.pdf_processor.process(pdf_path, source_name=source_name)
texts = [chunk.pop("text") for chunk in chunks]
self.add_bulk(texts, metadata_list=chunks)
```
This is the whole method. `process()` returns a list of dicts, one per
chunk, each looking like:
```python
{"text": "...", "chunk_id": 0, "start_char": 0, "end_char": 245,
 "page": 1, "source": "my_doc"}
```
The list comprehension `[chunk.pop("text") for chunk in chunks]` does two
things at once: it *removes* `"text"` from each dict (via `.pop`, which both
returns and deletes) and collects those removed values into a new list. So
after this line, `texts` is `["chunk one's text", "chunk two's text", ...]`
and each dict in `chunks` no longer has a `"text"` key — it's now pure
metadata (page number, source, offsets). That's deliberate: we don't want
the text stored twice (once as its own field, once buried in metadata).

**Step 4 — `pdf.py: PdfProcessor.process()` → `chunk_page()`** (happened
inside step 3, but let's look inside it)
```python
def process(self, pdf_path, source_name=None):
    pages = self.extract_text_pages(pdf_path)   # list[str], one per page
    ...
    for page_idx, page_text in enumerate(pages, start=1):
        page_chunks = self.chunk_page(page_text, page_idx)
        for c in page_chunks:
            c["source"] = source_name
            all_chunks.append(c)
    return all_chunks
```
`extract_text_pages` uses PyMuPDF (`fitz`) to pull raw text per page.
`chunk_page` then:
1. splits the page on blank lines (`\n\s*\n`) into paragraphs
2. merges any paragraph shorter than `min_chunk_chars` (default 40) into a
   neighbor, so a lone page number like `"7"` doesn't become its own chunk
3. for any paragraph still longer than `chunk_size`, calls
   `chunk_by_length()` (from `utils.py`) to slice it into overlapping pieces
4. returns one dict per final chunk, with page number and character offsets

**Step 5 — `app.py: PAIISystem.add_bulk()`**
```python
def add_bulk(self, texts, metadata_list=None):
    embeddings = self.embedding_model.embed(texts)
    embeddings = ensure_2d_float32(embeddings)
    return self.vector_db.add_bulk(texts, embeddings, metadata_list=metadata_list)
```
`self.embedding_model.embed(texts)` is where the actual ML happens — every
chunk of text becomes a row in a 2D NumPy array. If you have 12 chunks and
the model produces 384-dimensional vectors, you get back an array shaped
`(12, 384)`. `ensure_2d_float32` (in `utils.py`) is just a safety net —
FAISS is picky and wants `float32`, not the `float64` NumPy sometimes
defaults to.

**Step 6 — `db.py: FaissStore.add_bulk()`**
This is the heart of the "database" part. For each `(text, metadata)` pair:
- compute a SHA-256 hash of the text (`hashlib.sha256(...).hexdigest()`) —
  this is the dedup fingerprint
- if that hash is already known (via `self._hash_to_id`, a dict), skip
  adding it again and reuse the old ID
- otherwise, assign it the next integer ID (`self.next_id`, incrementing),
  and build the final metadata dict: the original metadata plus
  `id`, `text`, `text_hash`, `created_at`

Once every chunk in the batch has been sorted into "new" or "duplicate":
```python
if new_rows:
    new_ids = np.array([ids[r] for r in new_rows], dtype=np.int64)
    self.index.add_with_ids(vecs[new_rows], new_ids)   # -> FAISS
    self.metadata.update(new_entries)                  # -> in-memory dict
    self._hash_to_id.update(batch_hash_to_id)
    self.next_id = next_id
    self._save()                                        # -> disk, once
```
`self.index.add_with_ids(vectors, ids)` is a FAISS call: "store these
vectors, and remember each one by *this specific integer*, not just by
insertion order." That's what lets us later say "FAISS returned ID 7" and
look up `self.metadata[7]` and get the right text back. This is the
`IndexIDMap2` wrapper's whole job — a plain FAISS index only supports
"the 7th vector I added," which breaks the moment you delete something or
reload from disk with gaps.

`self._save()` writes both files to disk — see step 7.

**Step 7 — `db.py: FaissStore._save()`**
```python
def _save(self):
    # metadata first
    temp_metadata = str(self.metadata_path) + ".tmp"
    with open(temp_metadata, "w") as f:
        for _id, entry in sorted(self.metadata.items()):
            f.write(json.dumps(entry) + "\n")
    os.replace(temp_metadata, str(self.metadata_path))

    # then the FAISS index
    temp_index = str(self.index_path) + ".tmp"
    faiss.write_index(self.index, temp_index)
    os.replace(temp_index, str(self.index_path))
```
Notice the **write-to-temp-file-then-rename** pattern, twice. `os.replace`
is atomic on POSIX systems — it either fully succeeds or doesn't happen at
all, there's no in-between state where the file is half-written. If the
process crashes mid-`json.dumps`, the `.tmp` file might be garbage, but
`text_data.jsonl` itself is never touched until the rename, so it's always
either the old complete version or the new complete version. This is a
pattern worth remembering; you'll want it any time you're overwriting a
file that something else might be reading concurrently.

**Step 8 — back to disk, ready for search**
`data/text_data.jsonl` now has one JSON object per line, e.g.:
```json
{"chunk_id": 0, "start_char": 0, "end_char": 245, "page": 1, "source": "my_doc", "id": 0, "text": "...", "text_hash": "a1b2...", "created_at": "2026-07-07T18:03:00Z"}
```
`data/faiss_index.bin` has the vectors, each tagged with the matching `id`.

**Now, searching.** `python -m paii.cli search "some query" --top-k 5` runs:

**`app.py: PAIISystem.search()`**
```python
query_embeddings = self.embedding_model.embed([query])
query_embeddings = ensure_2d_float32(query_embeddings)
results = self.vector_db.search(query_embeddings, top_k=top_k)
```
Same embedding model, same vector space — this is essential. If you embed
your documents with one model and your query with a different one, the
"distance" between them is meaningless; they're different coordinate
systems that happen to have the same number of dimensions.

**`db.py: FaissStore.search()`**
```python
distances, indices = self.index.search(qvec, top_k)

results = []
for idx, distance in zip(indices[0], distances[0]):
    if idx >= 0 and int(idx) in self.metadata:
        entry = self.metadata[int(idx)]
        score = score_from_distance(distance, metric=self.metric)
        results.append(SearchResult(text=entry["text"], score=score, metadata=...))
```
`self.index.search(qvec, top_k)` is the actual FAISS nearest-neighbor
search. It returns two parallel arrays: `indices` (which stored IDs are
closest) and `distances` (how far away, in whatever units the metric uses —
raw squared distance for L2, dot product for cosine). The loop turns each
raw `(id, distance)` pair back into a human-readable `SearchResult` by
looking the ID up in `self.metadata`. `score_from_distance` (in `utils.py`)
converts the raw FAISS number into an intuitive 0–1 "similarity" score.

That's the entire round trip: text → chunks → vectors → FAISS + JSONL →
query vector → nearest neighbors → text again.

---

## 4. File-by-file, with "level up" notes

### `config.py`

```python
PROJECT_ROOT = Path(__file__).parent.parent.parent
DATA_DIR = PROJECT_ROOT / "data"
DATA_DIR.mkdir(exist_ok=True)
```

`__file__` is a special variable Python fills in automatically: the path to
the current file. `Path(__file__)` wraps it in a `pathlib.Path` object,
which is the modern way to work with filesystem paths (vs. the older
`os.path.join(...)` style). `.parent` walks up one directory each time.

**🐛 Try this yourself:** count the `.parent`s. `config.py` lives at
`paii-ml/paii/config.py`. One `.parent` gets you to `paii-ml/paii/` (the
package folder). Two gets you to `paii-ml/` (the repo root — what
`PROJECT_ROOT` *should* be). This code has **three**, which lands one level
above the repo, at `.../001P/`. I checked, and there's already an empty
`001P/data/` folder sitting there — proof this has been silently
misfiring. This is a genuinely good first bug to fix: open `config.py`,
delete one `.parent`, and confirm (with `python -c "from paii import
config; print(config.DATA_DIR)"`) that it now points inside `paii-ml/`.

**Level up:** `Path` objects support `/` for joining (`DATA_DIR = PROJECT_ROOT
/ "data"`) instead of string concatenation. They also have `.exists()`,
`.mkdir()`, `.name`, `.suffix`, etc. — worth learning over raw string paths.

### `utils.py`

Pure functions — no state, no classes needed. Good place to practice: try
writing a new one (e.g. `chunk_by_sentences`) without breaking anything
else, since nothing depends on internal state here.

```python
def ensure_2d_float32(array: np.ndarray) -> np.ndarray:
    try:
        array = np.asarray(array, dtype=np.float32)
    except (ValueError, TypeError) as e:
        raise ValueError(f"Cannot convert array to float32: {e}")

    if array.ndim == 1:
        array = array.reshape(1, -1)
    elif array.ndim != 2:
        raise ValueError(f"Expected 1D or 2D array, got {array.ndim}D")

    return np.ascontiguousarray(array)
```

- `except (ValueError, TypeError) as e:` — catching a *tuple* of exception
  types with one handler. Read it as "if either of these goes wrong, do the
  same thing."
- `raise ValueError(...) from e` isn't used here, but you'll see that
  pattern elsewhere in the codebase (`raise ImportError(...) from exc` in
  `llm.py`). It chains the new exception to the original one so you don't
  lose the traceback when debugging. **Level up**: try adding `from e` to
  the `raise` here and see how the printed traceback changes.
- `array.reshape(1, -1)` — the `-1` means "figure this dimension out for
  me." A 1D array of 384 numbers becomes a `(1, 384)` 2D array: one row,
  384 columns. FAISS always wants rows-of-vectors, even for a single vector.

```python
def clean_text(text: str) -> str:
    text = text.strip()
    text = re.sub(r'[^\S\n]+', ' ', text)
    text = re.sub(r' ?\n ?', '\n', text)
    text = re.sub(r'\n{3,}', '\n\n', text)
    return text
```

Regex breakdown, since these are dense:
- `[^\S\n]+` — `\S` means "non-whitespace"; `[^\S\n]` means "whitespace,
  but not a newline" (spaces, tabs). The `+` means "one or more in a row."
  So this line collapses runs of spaces/tabs into one space, *without*
  touching newlines.
- `' ?\n ?'` — an optional space, a newline, an optional space. Cleans up
  stray spaces that end up hugging a newline.
- `'\n{3,}'` — three or more newlines in a row, replaced with exactly two
  (i.e., cap it at one blank line). `{3,}` means "3 or more"; you'll also
  see `{2,4}` (a range) or `{3}` (exactly 3) in other regexes.

**Level up:** `re.sub(pattern, replacement, text)` always returns a new
string — strings in Python are immutable, so nothing here is being edited
in place. If you find yourself writing `text = text.replace(...)` five
times in a row, that's a sign you could chain `re.sub` calls or build one
combined pattern, same as this function does.

```python
def chunk_by_length(text, chunk_size=500, overlap=50):
    if overlap >= chunk_size:
        raise ValueError(f"overlap ({overlap}) must be smaller than chunk_size ({chunk_size})")
    ...
    while start < len(text):
        end = min(start + chunk_size, len(text))
        chunk = text[start:end]
        chunks.append(chunk)
        start = end - overlap if end < len(text) else len(text)
    return chunks
```

- `min(start + chunk_size, len(text))` — "whichever is smaller." Prevents
  slicing past the end of the string on the last chunk.
- `text[start:end]` — Python slicing. `end` is exclusive (goes up to but
  not including that index), which is why `end = min(start + chunk_size,
  len(text))` correctly gives you at most `chunk_size` characters.
- `start = end - overlap if end < len(text) else len(text)` — a **ternary
  expression**: `value_if_true if condition else value_if_false`, all on
  one line. Equivalent to:
  ```python
  if end < len(text):
      start = end - overlap
  else:
      start = len(text)
  ```
  Both are correct; the ternary is more compact once you're used to reading
  it, but if it ever feels like a squint, write the `if/else` version
  instead — there's no performance difference, it's purely about what's
  clearer to you.

The `if overlap >= chunk_size: raise ValueError(...)` guard at the top is a
good example of **failing fast**: check the impossible input immediately
and refuse it with a clear message, rather than letting the code silently
loop forever (which is what used to happen here — `start` would never
advance past `end`, so the `while` condition never became false).

### `pdf.py`

```python
class PdfProcessor:
    def __init__(self, chunk_size: int = 500, chunk_overlap: int = 50, min_chunk_chars: int = 40):
        self.chunk_size = chunk_size
        self.chunk_overlap = chunk_overlap
        self.min_chunk_chars = min_chunk_chars
```

This is a **class with only configuration in `__init__`** — no work happens
at construction time, just remembering settings for later. `self.x = x` is
the standard pattern: "take the value that was passed in, hang onto it on
this specific instance." Every `PdfProcessor()` you create can have
different settings without stepping on each other.

```python
paras = [p.strip() for p in re.split(r"\n\s*\n", text) if p.strip()]
```

A **list comprehension with a filter**. Read it right-to-left-ish:
1. `re.split(r"\n\s*\n", text)` — split the text wherever there's a blank
   line (a newline, optional whitespace, another newline)
2. `for p in ...` — loop over each resulting piece
3. `if p.strip()` — but only keep it if it's not empty/whitespace-only
   after stripping
4. `p.strip()` (the expression before `for`) — and when you keep it, store
   the stripped version, not the raw one

The equivalent longhand:
```python
paras = []
for p in re.split(r"\n\s*\n", text):
    if p.strip():
        paras.append(p.strip())
```
Both do exactly the same thing. List comprehensions are just a more compact
way to write "build a list by looping and optionally filtering." **Level
up exercise:** find the other list comprehensions in this codebase
(`utils.py`, `db.py`'s `search()` has a dict comprehension) and rewrite each
as a plain `for` loop on paper — it's a great way to build the pattern-
matching muscle for reading them fast later.

```python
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
```

This is the fragment-merging logic (headers, page numbers, etc. getting
folded into a real paragraph instead of becoming their own tiny chunk).
`merged[-1]` — negative indexing, `-1` means "the last element." This is
one of Python's nicer conveniences; no need for `merged[len(merged) - 1]`.

The state machine here is worth tracing by hand once: `pending` holds a
too-short fragment that hasn't found a home yet (because `merged` is still
empty — there's nothing to attach it to yet). The next time through the
loop, if `pending` is non-empty, it gets glued onto the front of the
current paragraph before any other check happens.

### `embeddings.py`

```python
class EmbeddingModel(ABC):
    @abstractmethod
    def embed(self, texts: List[str]) -> np.ndarray:
        ...

    @property
    @abstractmethod
    def dim(self) -> int:
        ...
```

This is an **abstract base class (ABC)**. It defines a *shape* — "anything
calling itself an `EmbeddingModel` must have an `embed()` method and a
`dim` property" — without providing an implementation. You can't do
`EmbeddingModel()` directly (Python will refuse it: "Can't instantiate
abstract class"). You can only create a *subclass* that fills in both
methods, like `SentenceTransformerEmbedding` or `OpenAIEmbedding` do.

Why bother? Because `app.py` only ever talks to `self.embedding_model.embed(...)`
and never checks *which* class it is. Swap `SentenceTransformerEmbedding`
for `OpenAIEmbedding` and every other line of `app.py`, `db.py`, `cli.py`
keeps working unchanged. This pattern is called **programming to an
interface, not an implementation** — one of the more useful ideas in
software design once it clicks.

`@property` turns a method into something you access *without*
parentheses: `model.dim` instead of `model.dim()`. It signals "this looks
like reading a plain attribute, but there's actually a small computation
behind it" — here, the local model doesn't know its own output size until
it's actually run once:

```python
@property
def dim(self) -> int:
    if self._dim is None:
        test_embedding = self.model.encode(["test"])
        self._dim = int(test_embedding.shape[1])
    return self._dim
```

This is **lazy caching**: `self._dim` starts as `None`; the first time
`.dim` is accessed, it does the (somewhat expensive) work of running the
model once to find out the vector size, then remembers the answer so every
later access is instant. **Level up:** this exact pattern — "compute once,
cache in `self._x`, check `if self._x is None`" — shows up constantly.
Python 3.8+ also has `functools.cached_property` as a decorator that does
this automatically:
```python
from functools import cached_property

@cached_property
def dim(self) -> int:
    test_embedding = self.model.encode(["test"])
    return int(test_embedding.shape[1])
```
Same behavior, less boilerplate — worth trying as a refactor exercise on
`SentenceTransformerEmbedding.dim`.

```python
class EmbeddingFactory:
    @staticmethod
    def get(provider: str, **kwargs) -> EmbeddingModel:
        if provider == "local":
            ...
            return SentenceTransformerEmbedding(model_name=model_name)
        elif provider == "openai":
            ...
            return OpenAIEmbedding(...)
        else:
            raise ValueError(f"Unknown provider: {provider}. Choose 'local' or 'openai'.")
```

`@staticmethod` means "this method doesn't need `self` — it doesn't touch
any particular instance's data, it's just grouped inside this class for
organization." You call it as `EmbeddingFactory.get("local")`, not
`EmbeddingFactory().get("local")` — no instance required.

`**kwargs` collects any extra keyword arguments the caller passes into a
dict called `kwargs`. So `EmbeddingFactory.get("local", model_name="foo")`
puts `{"model_name": "foo"}` into `kwargs`. Then
`kwargs.get("model_name", "all-MiniLM-L6-v2")` reads it back out, with a
default if it wasn't provided. This is how `app.py` can accept arbitrary
provider-specific options (`api_key`, `model_name`, `batch_size`, ...)
without every layer needing to know about all of them individually — it
just forwards `**embedding_kwargs` down the chain.

This whole class is called the **Factory pattern**: a single function whose
job is "give me the right object for this string." It's a common way to
avoid `if provider == "local": ... elif ... elif ...` sprawled across
multiple files.

### `db.py`

Already walked through most of this in section 3. A few extra notes:

```python
@dataclass
class SearchResult:
    text: str
    score: float
    metadata: Dict[str, Any]
```

`@dataclass` is a decorator that auto-generates the boring parts of a class
for you: `__init__` (so you can write `SearchResult(text="x", score=0.9,
metadata={})`), `__repr__` (so printing it looks nice), and `__eq__` (so
two `SearchResult`s with the same fields compare equal). Without
`@dataclass`, you'd write:
```python
class SearchResult:
    def __init__(self, text, score, metadata):
        self.text = text
        self.score = score
        self.metadata = metadata
```
plus more code if you wanted printing/comparison to work well. Use
`@dataclass` any time a class is mostly "a bundle of named fields" with
little or no custom logic.

```python
self._hash_to_id: Dict[str, int] = {}
```

The `: Dict[str, int]` part is a **type hint** — it doesn't change runtime
behavior at all (Python doesn't enforce it), but it documents "this dict
maps hash strings to integer IDs" for you, your editor, and tools like
`mypy`. Type hints are one of the highest-leverage habits to build: they
turn into free documentation and let your editor warn you before you run
the code, e.g. if you tried `self._hash_to_id["x"] = "not an int"`.

```python
results = {k: v for k, v in entry.items() if k not in ["id", "text", "created_at"]}
```

A **dict comprehension** — same idea as the list comprehension above, but
building a dict instead. `entry.items()` gives `(key, value)` pairs;
`k not in [...]` filters some of them out. This is how `search()` strips
the internal bookkeeping fields (`id`, `text`, `created_at` — already
returned separately on the `SearchResult`) out of the metadata dict shown
to the caller.

```python
class FaissStore:
    def __init__(self, dim: int = 384, index_path: str = "data/faiss_index.bin", ...):
```

Notice `dim` defaults to `384` — that's specifically the output size of the
default local embedding model (`all-MiniLM-L6-v2`). If you ever swap
embedding models, the `dim` the `FaissStore` was built with and the `dim`
your new model produces must match, or every `add()`/`search()` call raises
a `ValueError`. This is exactly why Phase 1 of the earlier cleanup added a
dimension check on reload — mismatched dims used to fail confusingly deep
inside FAISS instead of with a clear message up front.

### `app.py`

The **composition root** — the one place that decides which concrete
classes get wired together. Everything else in the package could, in
principle, be used standalone (you could import `FaissStore` and use it
without ever touching `PAIISystem`). `app.py` is what makes it a coherent
"system" rather than a pile of separately-useful parts.

```python
def __init__(self, embedding_model=None, vector_db=None, embedding_provider="local", **embedding_kwargs):
    if embedding_model is None:
        embedding_model = EmbeddingFactory.get(embedding_provider, **embedding_kwargs)
    self.embedding_model = embedding_model
```

This is **dependency injection with a sensible default** — a very useful
pattern for testability. If you don't pass `embedding_model`, `PAIISystem`
builds a real one for you (convenient for normal use). But in tests, you
can hand it a fake, lightweight stand-in (see `tests/test_bulk_ingest.py`'s
`FakeEmbedding` class) so tests run in milliseconds instead of loading an
actual ML model. Any time you see `param=None` followed by `if param is
None: param = <build a real one>`, that's this pattern.

### `cli.py`

Just argparse wiring `sys.argv` strings to `PAIISystem` method calls, plus
a `try/except` around the dispatch so errors print a clean message instead
of a raw traceback (unless `--verbose` is passed, which shows the full
traceback via `exc_info=args.verbose`).

```python
subparsers = parser.add_subparsers(dest="command", help="Command to run")
add_parser = subparsers.add_parser("add", help="Add text to the index")
```

This is how you get `git`-style subcommands (`paii add ...`, `paii search
...`) instead of one flat pile of flags. `dest="command"` means
`args.command` will hold whichever subcommand name was used.

### `llm.py`

Not currently called from anywhere else in `paii/` — `app.py` doesn't use
it. It defines the same ABC pattern as `embeddings.py` (`LLMModel` with
`OpenAILLM`, `LocalLLM`, `DeepseekLLM` subclasses) for the "Generation"
half of RAG: taking retrieved chunks and asking a language model to
compose an answer from them. Worth knowing it exists, but there's no
"trace the data through it" story yet because nothing wires a `search()`
result into a `generate()` call. That'd be a solid next feature to build
once you're comfortable with the retrieval half — see the exercises below.

---

## 5. Python idioms glossary (all pulled from this actual codebase)

| Idiom | Example (paraphrased) | What it means |
|---|---|---|
| f-string | `f"Added entry {entry_id}"` | Embed expressions directly in a string. Faster to read/write than `"Added entry %s" % entry_id` or `.format()`. |
| List comprehension | `[p.strip() for p in paras if p]` | Build a list with a loop + optional filter, in one line. |
| Dict comprehension | `{k: v for k, v in d.items() if ...}` | Same idea, building a dict. |
| Ternary expression | `x if cond else y` | Inline if/else that produces a value. |
| `@property` | `def dim(self): ...` accessed as `.dim` | Method that reads like an attribute. |
| `@staticmethod` | `EmbeddingFactory.get(...)` | Method that doesn't need `self`/instance data. |
| `@dataclass` | `class SearchResult: text: str; ...` | Auto-generates `__init__`/`__repr__`/`__eq__` for simple data-holding classes. |
| ABC / `@abstractmethod` | `class EmbeddingModel(ABC)` | Defines a required interface; can't instantiate directly, only via a subclass that fills in the blanks. |
| Type hints | `def embed(self, texts: List[str]) -> np.ndarray` | Documents expected types; checked by tools like mypy, not by Python itself at runtime. |
| `Optional[X]` | `Optional[Dict[str, Any]] = None` | Shorthand for "`X` or `None`." |
| `**kwargs` | `def get(provider, **kwargs)` | Collects extra keyword arguments into a dict, for forwarding to something else. |
| `with open(...) as f:` | file writes in `db.py` | Context manager — guarantees the file gets closed even if an exception happens partway through. |
| negative indexing | `merged[-1]` | Last element of a list, without computing `len(merged) - 1`. |
| `enumerate(x, start=1)` | `for page_idx, page_text in enumerate(pages, start=1)` | Loop with an index, starting the count at 1 instead of the default 0. |
| write-temp-then-`os.replace` | `_save()` in `db.py` | Atomic file writes — never leaves a half-written file in the real path. |
| lazy caching (`if self._x is None`) | `.dim` properties | Compute expensive things once, remember the answer. |
| dependency injection with default | `def __init__(self, embedding_model=None): if embedding_model is None: ...` | Accept a real object, but build a sensible default if none is given — makes testing with fakes easy. |

---

## 6. Exercises, roughly in order of difficulty

Answer-key tests for each of these live in `EXERCISE_ANSWER_KEYS.md` —
they're kept out of the live `tests/` suite on purpose (they test features
that don't exist yet), but each one is a real, copy-pasteable pytest test
you can drop into `tests/` to get red/green feedback while you work.

1. **Fix the `PROJECT_ROOT` bug** in `config.py` (see section 4). Verify
   with `python -c "from paii import config; print(config.DATA_DIR)"`
   before and after.
2. **Add a `min_score` filter** to `PAIISystem.search()` — an optional
   argument that drops results below some similarity score before
   returning them. You'll touch `app.py` only; `db.py` doesn't need to
   change.
3. **Write `chunk_by_sentences(text, max_chunk_size)` in `utils.py`** as an
   alternative to `chunk_by_length`/`chunk_by_paragraphs` — split on
   sentence boundaries (`. `, `! `, `? `) instead of raw character counts.
   Add a test in `tests/test_utils.py` alongside the existing chunking
   tests.
4. **Wire `llm.py` into `app.py`.** Add a method like
   `PAIISystem.ask(query, top_k=3)` that calls `search()`, joins the
   resulting chunks into a prompt, and calls an `LLMModel.generate()` on
   it. This is the piece that would turn this from "retrieval" into
   actual "RAG."
5. **Add a `FaissStore.delete(entry_id)` method.** This is harder than it
   sounds — FAISS's `IndexIDMap2` supports `remove_ids`, but you'll need
   to think through what happens to `self.metadata`, `self._hash_to_id`,
   and whether `_save()` still needs to run afterward. Good exercise in
   reading FAISS's docs and reasoning about the invariants this file
   already relies on (see the comments in `_save()` and `_validate_loaded_index()`
   for the kind of failure modes to worry about).

For each exercise: run `pytest tests/ -q` before and after. If it passes
both times, you haven't broken anything else — that's the safety net that
lets you make changes confidently instead of guessing.
