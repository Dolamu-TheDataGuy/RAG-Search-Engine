# Semantic & Chunked Search — Bug-Fix Review Notes

> [!NOTE]
> These original review notes have been merged into the unified documentation at [`docs/Architecture_Lesson_Learnt.md`](./Architecture_Lesson_Learnt.md), which is the up-to-date reference for the full codebase.

A structured breakdown of the changes made in `cli/semantic_search.py` and the documentation, **why** they were necessary, and **how they change the behavior and reliability of the entire search engine** compared to its initial state.

---

## Why These Changes Were Made

In a RAG retrieval engine, errors in the retrieval layer are especially dangerous because **most of them fail silently**:
- Returning the wrong document (`documents[id]` instead of `document_map[id]`) still prints plausible-looking movie titles and similarity scores — you might never notice until you read the description carefully, and an LLM downstream would hallucinate or answer from the wrong movie.
- Loading stale embeddings or splitting caches across directories (`cache/` vs `cli/cache/`) wastes compute, hides corpus updates, and breaks commands depending on which folder you run them from.
- Dropping short descriptions or hanging on invalid chunking parameters makes the pipeline fragile as soon as you test new inputs or swap in another dataset.

These changes were made to ensure the semantic and chunked retrieval engines are **accurate, deterministic, portable across working directories, and safe to compose into hybrid search** (where BM25 and semantic search must agree on the exact same document IDs and cache directory).

---

## System-Wide Impact: Initial State vs. Current State

| System Dimension | Initial State | Current State | Impact on the Whole System |
|---|---|---|---|
| **Chunked search accuracy** | `search_chunks` indexed 0-based `self.documents` with 1-based movie IDs → every result returned the *wrong* movie (`id + 1`), and `id == 5000` threw `IndexError`. | Looks up movies via `self.document_map[movie_idx]` (populated in both `build_chunk_embeddings` and `load_or_create_chunk_embeddings`). | Chunked search now returns the **actual movie** that matched the query, with zero off-by-one crashes. Also ensures IDs align 1-to-1 with BM25 results when building hybrid search later. |
| **Cache architecture & portability** | Keyword search wrote to repo-root `CACHE_DIR`; semantic search wrote to relative `"cache/..."`; `build_chunk_embeddings` didn't create `cache/` at all (`FileNotFoundError` when run from `cli/`). | All three engines (keyword, document semantic, chunked semantic) read/write under `CACHE_DIR` (`<repo_root>/cache/`) and auto-create it via `os.makedirs(..., exist_ok=True)`. | Every CLI command works from any directory, no duplicate/orphaned `cli/cache/` folders are created, and all cached artifacts live in one predictable place. |
| **Cache freshness & API consistency** | `load_or_create_embeddings` silently kept stale vectors if the corpus size changed, and returned `None` on a cache miss instead of the newly built array. | Rebuilds automatically on both missing and stale caches, and consistently returns the NumPy embeddings array on every code path. | Updating `data/movies.json` no longer produces silent index-to-document mismatches, and callers can rely on the return value without checking `self.embeddings` manually. |
| **Chunking robustness** | `semantic_chunk` returned `[]` for 1-sentence texts when `overlap=1`, returned `[""]` on empty text, and entered an infinite loop if `overlap >= max_chunk_size`. | Validates parameters (`ValueError` on invalid bounds), returns `[]` on empty text, and preserves short/1-sentence inputs as a single chunk. | Safe for arbitrary CLI inputs and future datasets with short blurbs or empty fields — no silent document loss and no hung processes. |
| **Maintainability & onboarding** | `cli/semantic_search.py` had no docstrings or complete type hints, and `README.md` was out of sync with newer CLI commands (`embed-chunks`, `embed_query`). | Full Google-style docstrings + type annotations in `cli/semantic_search.py`, plus `docs/Architecture_Lesson_Learnt.md`, `docs/chunked_search_review.md`, and synced `README.md`. | Returning to the project after weeks away takes minutes instead of re-reading every line to remember schemas, invariants, and cache contracts. |

### Downstream Impact on Hybrid Search & RAG

These fixes directly enabled the **hybrid search** engine now implemented in `cli/hybrid_search.py` (`HybridSearch.weighted_search()` and `HybridSearch.rrf_search()`), which fuses BM25 scores/ranks from `InvertedIndex` with chunked semantic scores/ranks from `ChunkedSemanticSearch`:
1. **Consistent document identity:** Both `InvertedIndex.docmap` and `SemanticSearch.document_map` reliably key movies by `document["id"]`, so merging ranked lists by movie ID aligns scores accurately across engines.
2. **Single shared cache root (`CACHE_DIR`):** `HybridSearch` loads (or builds) both `index.pkl` and `chunk_embeddings.npy` in the same process directly from `<repo_root>/cache/` without path workarounds.

---

## Quick Summary

| # | Area | Problem | Fix |
|---|---|---|---|
| 1 | `SemanticSearch.load_or_create_embeddings` | Stale cache wasn't rebuilt; cache-miss returned `None` | Fall through to `return self.build_embeddings(documents)` on both missing and mismatched cache |
| 2 | `ChunkedSemanticSearch.search_chunks` & `build_chunk_embeddings` | Indexed 0-based `self.documents` with 1-based movie `id` (wrong movie + `IndexError` on ID 5000) | Look up via `self.document_map[movie_idx]` and populate `document_map` during `build_chunk_embeddings` |
| 3 | `SemanticSearch` & `ChunkedSemanticSearch` cache paths | Relative `"cache/..."` paths + missing `os.makedirs` in `build_chunk_embeddings` caused `FileNotFoundError` from `cli/` | Use `CACHE_DIR` from `lib.search_utils` and `os.makedirs(CACHE_DIR, exist_ok=True)` |
| 4 | `semantic_chunk` | Dropped 1-sentence texts when `overlap=1`; infinite loop when `overlap >= max_chunk_size` | Validate parameters, handle empty/short inputs explicitly, and break when `end >= len(splitted_text)` |

---

## Core Attributes & Variables Explained (With Examples)

Before diving into each fix, here is an explicit guide to every attribute and shared constant touched by these changes — what it stores, how it is structured in memory, and how the pieces connect.

### 1. `self.model` (`SentenceTransformer`)
- **Defined in:** `SemanticSearch.__init__` (inherited by `ChunkedSemanticSearch`).
- **What it is:** The pretrained neural network (`"all-MiniLM-L6-v2"` by default) that converts English text into a fixed-length list of 384 numbers (a vector) representing its semantic meaning.
- **How it's used:** `self.model.encode(texts)` returns a NumPy array of shape `(len(texts), 384)`.
- **Example:**
  ```python
  vec = self.model.encode(["a movie about entering people's dreams"])[0]
  # array([-0.0312, 0.0487, -0.0159, ..., 0.0214], dtype=float32)
  # vec.shape == (384,)
  ```

### 2. `self.documents` (`list[dict[str, Any]] | None`)
- **Defined in:** `SemanticSearch.__init__` (starts as `None`; populated when building or loading embeddings).
- **What it is:** A **0-indexed Python list** containing all 5,000 raw movie dictionaries loaded from `data/movies.json`.
- **Important detail:** Because Python lists start at index `0` while movie IDs start at `1`, `self.documents[0]` holds movie `id: 1`, and `self.documents[4999]` holds movie `id: 5000`.
- **Example:**
  ```python
  self.documents = [
      {
          "id": 1,
          "title": "Kaakha..Kaakha: The Police",
          "description": "A badly injured Anbuselvan (Suriya) is lying on the bank of a stream..."
      },
      {
          "id": 2,
          "title": "Grandview, U.S.A.",
          "description": "Eighteen-year-old Tim Pearson, a soon-to-be graduate of Grandview High School..."
      },
      # ... 5,000 items total (list indices 0..4999)
  ]
  ```

### 3. `self.document_map` (`dict[int, dict[str, Any]]`)
- **Defined in:** `SemanticSearch.__init__` (starts as `{}`; populated in `build_embeddings`, `load_or_create_embeddings`, `build_chunk_embeddings`, and `load_or_create_chunk_embeddings`).
- **What it is:** A **dictionary keyed by each movie's `"id"`** for instant O(1) lookup of a movie record when all you have is its ID.
- **Why it matters (and how it differs from `self.documents`):**
  - `self.documents[i]` looks up by **position in the list** (`0..4999`).
  - `self.document_map[movie_id]` looks up by **movie ID** (`1..5000`).
  - Mixing these two up was the root cause of Fix #2.
- **Example:**
  ```python
  self.document_map = {
      1: {
          "id": 1,
          "title": "Kaakha..Kaakha: The Police",
          "description": "A badly injured Anbuselvan (Suriya)..."
      },
      2: {
          "id": 2,
          "title": "Grandview, U.S.A.",
          "description": "Eighteen-year-old Tim Pearson..."
      },
      # ... key 5000 -> 5000th movie dict
  }

  # Side-by-side comparison:
  self.documents[0]["title"]     # "Kaakha..Kaakha: The Police" (position 0)
  self.document_map[1]["title"]  # "Kaakha..Kaakha: The Police" (movie ID 1)
  ```

### 4. `self.embeddings` (`np.ndarray | None`)
- **Defined in:** `SemanticSearch.__init__` (used by whole-document search; unused by `ChunkedSemanticSearch`).
- **What it is:** A **2D NumPy matrix** where each row is the 384-dimensional vector for **one entire movie** (encoded from `f"{title}: {description}"`).
- **Shape:** `(5000, 384)` — 1 row per movie, 384 float values per row.
- **Alignment rule:** Row `i` (`self.embeddings[i]`) always belongs to `self.documents[i]`.
- **Cached at:** `<repo_root>/cache/movie_embeddings.npy`.
- **Example:**
  ```python
  self.embeddings = np.array([
      [-0.0412,  0.0821, -0.0134, ...,  0.0520],  # row 0 -> self.documents[0] (movie id 1)
      [ 0.0195, -0.0640,  0.0311, ..., -0.0087],  # row 1 -> self.documents[1] (movie id 2)
      # ... 5,000 rows total
  ], dtype=np.float32)
  ```

### 5. `self.chunk_embeddings` (`np.ndarray | None`)
- **Defined in:** `ChunkedSemanticSearch.__init__` (starts as `None`; populated by `build_chunk_embeddings` / `load_or_create_chunk_embeddings`).
- **What it is:** A **2D NumPy matrix** where each row is the 384-dimensional vector for **one 4-sentence chunk** (with 1-sentence overlap) of a movie's description.
- **Shape:** `(total_chunks, 384)` — since each movie's description splits into multiple chunks, `total_chunks` is much larger than `5000`.
- **Cached at:** `<repo_root>/cache/chunk_embeddings.npy`.
- **Example:**
  ```python
  self.chunk_embeddings = np.array([
      [-0.0221,  0.0614, ...,  0.0189],  # row 0 -> movie id 1, chunk 0 (sentences 0..3)
      [-0.0108,  0.0752, ...,  0.0310],  # row 1 -> movie id 1, chunk 1 (sentences 3..6)
      [ 0.0045, -0.0419, ..., -0.0204],  # row 2 -> movie id 1, chunk 2 (sentences 6..9)
      [ 0.0332, -0.0588, ...,  0.0091],  # row 3 -> movie id 2, chunk 0 (sentences 0..3)
      # ... one row per chunk across all 5,000 movies
  ], dtype=np.float32)
  ```

### 6. `self.chunk_metadata` (`list[dict[str, Any]] | None`)
- **Defined in:** `ChunkedSemanticSearch.__init__` (starts as `None`; populated alongside `self.chunk_embeddings`).
- **What it is:** A **parallel list of metadata dicts** with the exact same length as `self.chunk_embeddings`. Because `self.chunk_embeddings` is just a flat matrix of numbers with no labels attached, `self.chunk_metadata[i]` tells you *which movie* and *which chunk* row `i` came from.
- **Fields in each dict:**
  - `"movie_idx"`: the source movie's `"id"` (`document["id"]`, **1-based** — despite the `_idx` suffix, it is an ID, not a 0-based list index).
  - `"chunk_idx"`: the 0-based position of this chunk within that movie (`0, 1, 2, ...`).
  - `"total_chunks"`: how many chunks that movie was split into.
- **In-memory vs. on-disk (`cache/chunk_metadata.json`):**
  - On disk, the JSON file wraps the list in a top-level object: `{"chunks": [...], "total_chunks": N}`.
  - In memory, `self.chunk_metadata` holds **only the `"chunks"` list**.
- **Example:**
  ```python
  self.chunk_metadata = [
      {"movie_idx": 1, "chunk_idx": 0, "total_chunks": 3},  # describes chunk_embeddings[0]
      {"movie_idx": 1, "chunk_idx": 1, "total_chunks": 3},  # describes chunk_embeddings[1]
      {"movie_idx": 1, "chunk_idx": 2, "total_chunks": 3},  # describes chunk_embeddings[2]
      {"movie_idx": 2, "chunk_idx": 0, "total_chunks": 5},  # describes chunk_embeddings[3]
      # ... same length as self.chunk_embeddings
  ]
  ```

### 7. `CACHE_DIR` (`str`, from `cli/lib/search_utils.py`)
- **What it is:** The absolute path to the single shared `<repo_root>/cache` folder, computed relative to `search_utils.py`'s file location (`__file__`) rather than the terminal's current working directory.
- **Example:**
  ```python
  CACHE_DIR = "/path/to/rag-search-engine/cache"
  os.path.join(CACHE_DIR, "chunk_embeddings.npy")
  # "/path/to/rag-search-engine/cache/chunk_embeddings.npy"
  ```

### How All Chunked Attributes Fit Together During `search_chunks`

```text
  query string ("dream heist")
        │
        ▼  self.model.encode([query])[0]
  query_embedding (shape: 384,)
        │
        ▼  cosine similarity against every row i
  self.chunk_embeddings[i]  ──(same index i)──▶  self.chunk_metadata[i]
  (384-dim chunk vector)                         {"movie_idx": 42, "chunk_idx": 2, "total_chunks": 4}
                                                        │
                                                        ▼  keep highest score per movie_idx,
                                                           sort top `limit`, then look up:
                                                 self.document_map[42]
                                                        │
                                                        ▼
                                                 {"id": 42, "title": "...", "description": "..."}
```

---

## Detailed Breakdown

### 1. Stale Cache & Missing Return in `load_or_create_embeddings`

**What went wrong:**
```python
# Before
if os.path.exists("cache/movie_embeddings.npy"):
    self.embeddings = np.load("cache/movie_embeddings.npy")
    print("Loaded embeddings from cache.")
    if len(self.embeddings) == len(documents):
        return self.embeddings
else:
    print("No cached embeddings found. Building new embeddings.")
    self.build_embeddings(documents)
```

Two subtle control-flow bugs lived here:
1. **Stale cache:** If the cache file existed *and* `len(self.embeddings) != len(documents)` (e.g., movies were added/removed), Python skipped the `else:` block, never rebuilt the embeddings, and returned `None` while keeping stale vectors in `self.embeddings`.
2. **Missing `return`:** On a cache miss, `self.build_embeddings(documents)` ran, but its return value wasn't returned — so callers received `None` instead of the NumPy array.

**How it was fixed:**
```python
# After
movie_embeddings_path = os.path.join(CACHE_DIR, "movie_embeddings.npy")
if os.path.exists(movie_embeddings_path):
    self.embeddings = np.load(movie_embeddings_path)
    if len(self.embeddings) == len(documents):
        print("Loaded embeddings from cache.")
        return self.embeddings
    print("Cached embeddings are stale. Building new embeddings.")
else:
    print("No cached embeddings found. Building new embeddings.")

return self.build_embeddings(documents)
```

**Why this works:** Only a valid cache hit returns early. Both the stale-cache path and the missing-cache path naturally fall through to the single `return self.build_embeddings(documents)` line.

---

### 2. Off-by-One Movie Lookup (`IndexError` on ID 5000) in `search_chunks`

**What went wrong:**
In `build_chunk_embeddings`, metadata records each movie's **1-based ID**:
```python
"movie_idx": document["id"]  # values are 1..5000
```
But in `search_chunks`, the movie was retrieved by indexing the **0-based list** `self.documents`:
```python
# Before
movie = self.documents[movie_idx]  # list indices are 0..4999!
```

**Impact:**
- A chunk belonging to movie `id=1` (`self.documents[0]`) returned `self.documents[1]` (movie `id=2`) — **every single search result returned the wrong movie**.
- If movie `id=5000` scored in the top `limit`, `self.documents[5000]` crashed with `IndexError: list index out of range`.

**How it was fixed:**
```python
# After (in search_chunks)
movie = self.document_map[movie_idx]
```
And in `build_chunk_embeddings`, `self.document_map[document["id"]] = document` is now populated inside the loop so `document_map` is always ready even if `build_chunk_embeddings` is called directly without `load_or_create_chunk_embeddings`.

**Key takeaway:** Keep a clear mental boundary between:
- `self.documents[i]` → 0-based positional list (`0..N-1`)
- `self.document_map[doc_id]` → dictionary keyed by `document["id"]` (`1..N`, or arbitrary IDs)

---

### 3. Relative Cache Paths & Missing Directory Creation

**What went wrong:**
- `InvertedIndex` (`cli/lib/keyword_search.py`) writes to `CACHE_DIR` (`<repo_root>/cache`), resolved via `__file__`.
- `SemanticSearch` and `ChunkedSemanticSearch` used relative strings (`"cache/movie_embeddings.npy"`, `"cache/chunk_embeddings.npy"`, `"cache/chunk_metadata.json"`).
- `build_chunk_embeddings` did **not** create the `cache/` directory before calling `np.save(...)`.
- Because CLI commands are run from inside `cli/` (`cd cli && python semantic_search_cli.py ...`), `cli/cache/` didn't exist — causing `FileNotFoundError` when building chunk embeddings, and splitting caches between `<repo_root>/cache/` and `cli/cache/`.

**How it was fixed:**
- Imported `CACHE_DIR` from `lib.search_utils`.
- Replaced all hardcoded `"cache/..."` paths with `os.path.join(CACHE_DIR, ...)`.
- Added `os.makedirs(CACHE_DIR, exist_ok=True)` in both `build_embeddings` and `build_chunk_embeddings`.

**Why this works:** All search engines (keyword, semantic document, semantic chunk) now share one predictable `<repo_root>/cache/` folder regardless of which working directory you run the CLI from.

---

### 4. Sliding-Window Edge Cases in `semantic_chunk`

**What went wrong:**
```python
# Before
splitted_text = re.split(r'(?<=[.!?])\s+', text)
chunks = []
start = 0
while start + overlap < len(splitted_text):
    end = start + max_chunk_size
    chunk = splitted_text[start:end]
    chunks.append(" ".join(chunk))
    if overlap > 0:
        start += max_chunk_size - overlap
    else:
        start += max_chunk_size
return chunks
```

Three failure cases:
1. **1-sentence input with `overlap=1`:** `start + overlap < len(splitted_text)` evaluated `0 + 1 < 1` → `False` → returned `[]` (dropped the text completely).
2. **`overlap >= max_chunk_size`:** `step = max_chunk_size - overlap <= 0`, so `start` never advanced (or went backwards) → infinite loop.
3. **Empty/whitespace input:** `re.split(...)` on `""` returned `[""]` instead of `[]`.

**How it was fixed:**
```python
# After
if max_chunk_size <= 0:
    raise ValueError("max_chunk_size must be positive.")
if overlap < 0 or overlap >= max_chunk_size:
    raise ValueError("overlap must be non-negative and less than max_chunk_size.")

stripped = text.strip()
if not stripped:
    return []

splitted_text = re.split(r'(?<=[.!?])\s+', stripped)
if len(splitted_text) <= max_chunk_size:
    return [" ".join(splitted_text)]

chunks = []
start = 0
step = max_chunk_size - overlap
while start < len(splitted_text):
    end = start + max_chunk_size
    chunk = splitted_text[start:end]
    chunks.append(" ".join(chunk))
    if end >= len(splitted_text):
        break
    start += step
return chunks
```

**Trace example (`max_chunk_size=4, overlap=1`, so `step=3`):**
- 0 sentences (`""`) → `[]`
- 1 sentence (`["S1."]`) → `["S1."]`
- 4 sentences (`S1..S4`) → `["S1. S2. S3. S4."]`
- 5 sentences (`S1..S5`) → `["S1. S2. S3. S4.", "S4. S5."]`
- 7 sentences (`S1..S7`) → `["S1. S2. S3. S4.", "S4. S5. S6. S7."]` (stops via `end >= len(splitted_text)` without emitting a redundant trailing overlap-only chunk)

---

## Verification Performed

Verified with automated checks covering:
- `semantic_chunk`: empty/whitespace text, 1-sentence text with `overlap=1`, exact boundary sizes (4, 5, 7 sentences), `overlap=0`, and `ValueError` on invalid `(max_chunk_size, overlap)` pairs (`(0, 0)`, `(-1, 0)`, `(2, 2)`, `(2, 3)`, `(2, -1)`).
- `ChunkedSemanticSearch.search_chunks`: 1-based ID lookup including `id == 5000` on a 2-document corpus (verifying correct movie title and no `IndexError`).
- `CACHE_DIR` path resolution pointing to `<repo_root>/cache`.

---

## Remaining Optional Improvements (Not Applied Yet)

1. **Vectorize cosine similarity** in `search_chunks` with NumPy matrix-vector multiplication (`(chunk_embeddings @ query_embedding) / norms`) instead of a Python loop over every chunk.
2. **Align `search_chunks` score precision**: the return type hint & docstring were fixed to `list[dict[str, Any]]` (see [`docs/Architecture_Lesson_Learnt.md`](./Architecture_Lesson_Learnt.md)), while `round(score, 3)` can still be updated to `round(float(score), 4)` to match `:.4f` CLI printing and avoid `np.float32` scalars.
3. **Cache consistency check** in `load_or_create_chunk_embeddings` (`len(self.chunk_embeddings) == len(self.chunk_metadata)`).
4. **CLI naming consistency**: unify subcommand naming across `cli/semantic_search_cli.py` (currently `embed-chunks`, `semantic-chunk`, `search-chunked` use hyphens while `embed_text`, `verify_embeddings`, `embed_query` use underscores) and wrap `search-chunked` setup in a helper function in `cli/semantic_search.py`.
