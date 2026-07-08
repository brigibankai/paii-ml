# Known Issues

Findings from a recent working session, documented here rather than fixed
directly — a couple of these double as exercises in `CODE_WALKTHROUGH.md`,
and the rest are worth a deliberate look rather than a drive-by patch. Each
entry says how it was verified and what the fix would look like.

---

## 1. `config.py`: `PROJECT_ROOT` resolves one directory above the repo

**File:** `paii/config.py`, line 10

```python
PROJECT_ROOT = Path(__file__).parent.parent.parent
```

`config.py` lives at `paii-ml/paii/config.py`. One `.parent` reaches
`paii-ml/paii/` (the package dir), two reaches `paii-ml/` (the repo root —
what `PROJECT_ROOT` should be). This line has three, landing one level
*above* the repo.

**Verified:**
```
$ python3 -c "from pathlib import Path; print(Path('paii/config.py').resolve().parent.parent.parent)"
/Users/brigido/Desktop/001P
$ ls /Users/brigido/Desktop/001P/data
# exists — empty — proof DATA_DIR has been writing outside the repo
```

**Suggested fix:** drop one `.parent`:
```python
PROJECT_ROOT = Path(__file__).parent.parent
```
Then move (or just re-ingest into) whatever ended up in the sibling
`data/` folder above the repo.

---

## 2. `llm.py`: `OpenAILLM.generate()` uses an SDK API that no longer exists

**File:** `paii/llm.py`, `OpenAILLM.generate()`

```python
resp = self._openai.ChatCompletion.create(
    model=self.model,
    messages=[{"role": "user", "content": prompt}],
    max_tokens=max_tokens,
    temperature=temperature,
)
return resp.choices[0].message.content.strip()
```

This is the `openai` Python SDK's pre-1.0 syntax. `pyproject.toml`
requires `openai>=1.0.0`, which restructured the client entirely —
`openai.ChatCompletion` is kept only as a compatibility stub that raises
on use.

**Verified** (openai 2.44.0, matching the `>=1.0.0` constraint):
```
>>> import openai
>>> openai.ChatCompletion.create(model="gpt-3.5-turbo", messages=[])
APIRemovedInV1: You tried to access openai.ChatCompletion, but this is no
longer supported in openai>=1.0.0 — see the README at
https://github.com/openai/openai-python for the API.
```
So `OpenAILLM.generate()` will raise `APIRemovedInV1` on its very first
real call — this path is currently unusable.

**Suggested fix:** mirror the pattern `embeddings.py`'s `OpenAIEmbedding`
already uses correctly:
```python
from openai import OpenAI

self.client = OpenAI(api_key=...)
...
resp = self.client.chat.completions.create(
    model=self.model,
    messages=[{"role": "user", "content": prompt}],
    max_tokens=max_tokens,
    temperature=temperature,
)
return resp.choices[0].message.content.strip()
```

---

## 3. `llm.py`: `DeepseekLLM` depends on `requests`, which isn't declared anywhere

**File:** `paii/llm.py`, `DeepseekLLM.__init__` (`import requests`);
`pyproject.toml`, `[project] dependencies` / `[project.optional-dependencies]`

**Verified:** a clean virtualenv with every dependency from
`pyproject.toml` installed still fails on `DeepseekLLM()`:
```
ModuleNotFoundError: No module named 'requests'
```

**Suggested fix:** add an optional-dependency group, consistent with how
`openai` and `secrets` are already split out:
```toml
[project.optional-dependencies]
deepseek = [
    "requests>=2.28.0",
]
```

---

## 4. `llm.py`: `DeepseekLLM`'s endpoint/payload shape looks inconsistent with DeepSeek's actual API

**File:** `paii/llm.py`, `DeepseekLLM`

```python
DEFAULT_ENDPOINT = "https://api.deepseek.ai/v1/generate"
...
payload: Dict = {"prompt": prompt, "max_tokens": max_tokens, "temperature": temperature}
```

**Not independently verified against a live call** (no DeepSeek account
in this session), so treat this as a "check before you rely on it," not
a confirmed break — but as far as I can tell, DeepSeek's public API is
OpenAI-compatible: base URL `api.deepseek.com` (not `.ai`), a
`/chat/completions` path, and a `messages` array rather than a flat
`prompt` string. Worth confirming against DeepSeek's current docs before
trusting this path.

**Suggested fix (pending confirmation):** align with the OpenAI-style
shape the rest of the codebase already assumes, similar to item 2 above —
possibly by having `DeepseekLLM` reuse the `openai` SDK pointed at
DeepSeek's compatible endpoint, since that's DeepSeek's own documented
integration path, rather than hand-rolling `requests` calls.

---

## 5. `utils.py`: `clean_text()` and `chunk_by_paragraphs()` are dead code

**File:** `paii/utils.py`

**Verified:**
```
$ grep -rn "clean_text\|chunk_by_paragraphs" paii/ tests/
paii/utils.py: def clean_text(...)
paii/utils.py: def chunk_by_paragraphs(...)
tests/test_utils.py, tests/test_chunking.py: (tests for clean_text only)
```
Neither function is called from `pdf.py`, `app.py`, or `cli.py`.
`pdf.py`'s `chunk_page()` reimplements its own paragraph split inline
(`re.split(r"\n\s*\n", text)`) instead of calling `chunk_by_paragraphs()`,
and raw PDF text is never run through `clean_text()` before chunking at
all — meaning whatever odd whitespace `fitz`/PyMuPDF extracts goes
straight into the index unnormalized.

**Suggested fix:** pick one:
- Call `clean_text()` on each page's extracted text at the top of
  `chunk_page()`, since that's presumably what it was meant for; or
- If `pdf.py`'s inline splitting is intentionally the replacement for
  `chunk_by_paragraphs()`, delete both functions and their tests instead
  of leaving unreachable code around.

---

## 6. `cli.py` has no way to use the encrypted secrets store added this session

**File:** `paii/cli.py`

The new `paii/api_keys.py` / `paii/_secrets.py` password-encrypted key
store (see recent "Silo API keys" commit) is only reachable from the
Python API (`api_keys.unlock(password)`) — `cli.py` still only supports
`--api-key <value>` or environment variables. Anyone using the CLI can't
opt into the encrypted store without writing their own script.

**Suggested fix:** add a `--use-secrets` flag to `cli.py` that prompts for
a password via `getpass.getpass()` and calls `api_keys.unlock(...)`
before constructing `PAIISystem`, e.g.:
```python
parser.add_argument("--use-secrets", action="store_true",
                     help="Unlock keys from the local encrypted secrets store")
...
if args.use_secrets:
    from paii import api_keys
    api_keys.unlock(getpass.getpass("secrets password: "))
```
