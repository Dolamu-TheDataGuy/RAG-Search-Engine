# Architecture & Developer Notes

Quick refresher for how the search engines, cache files, and CLI commands fit together.

## 1. Component & Class Map

- **Keyword engine** — `cli/lib/keyword_search.py`
  - `InvertedIndex`: tokenized/stemmed inverted index + TF, IDF, TF-IDF, and BM25 scoring.
  - Wired via `cli/keyword_search_cli.py`.
- **Semantic engine** — `cli/semantic_search.py`
  - `SemanticSearch`: embeds each movie as one vector (`"<title>: <description>"`) with `all-MiniLM-L6-v2` and ranks documents by cosine similarity.
  - `ChunkedSemanticSearch(SemanticSearch)`: inherits `all-MiniLM-L6-v2` (`model_name="all-MiniLM-L6-v2"`), splits each movie's `description` into overlapping 4-sentence chunks (`overlap=1`), and stores chunk vectors alongside parallel metadata.
  - Wired via `cli/semantic_search_cli.py`.
- **Hybrid engine & query enhancement** — `cli/hybrid_search.py`
  - `HybridSearch`: combines `InvertedIndex` (BM25) and `ChunkedSemanticSearch` (dense chunk embeddings using `all-MiniLM-L6-v2`) for weighted (`weighted_search`) and Reciprocal Rank Fusion (`rrf_search`) hybrid search.
  - Fusion helpers: `normalize_scores()` (min-max normalization to `[0.0, 1.0]`), `hybrid_score()` (`alpha * bm25 + (1 - alpha) * semantic`), and `rrf_score()` (`1 / (k + rank)`).
  - LLM query enhancement: `enhance_query(query, method)` supporting `"spell"`, `"rewrite"`, and `"expand"` via OpenRouter (`openrouter/free`) using the OpenAI Python SDK.
  - Wired via `cli/hybrid_search_cli.py`.
- **LLM smoke test** — `cli/test_llm.py`
  - Standalone script that loads `OPENROUTER_API_KEY` from `.env`, sends a test chat completion request to OpenRouter (`openrouter/free`), and prints the response plus prompt/completion token usage.
- **Shared utilities** — `cli/lib/search_utils.py`
  - `load_movies()`, `load_stopwords()`, BM25 defaults (`DEFAULT_SEARCH_LIMIT`, `BM25_K1`, `BM25_B`), `PROJECT_ROOT`, and `CACHE_DIR`.

### Text Embedding Model Summary

| Engine / Class | Model | Library | Vector Dimensions | Where Configured |
|---|---|---|---|---|
| `SemanticSearch` | `all-MiniLM-L6-v2` | `sentence-transformers` (`SentenceTransformer`) | `384` | `cli/semantic_search.py` (`__init__(self, model="all-MiniLM-L6-v2")`) |
| `ChunkedSemanticSearch` | `all-MiniLM-L6-v2` | `sentence-transformers` (`SentenceTransformer`) | `384` | `cli/semantic_search.py` (`__init__(self, model_name="all-MiniLM-L6-v2")`) |
| `HybridSearch` (semantic leg) | `all-MiniLM-L6-v2` | Inherited via `ChunkedSemanticSearch()` | `384` | `cli/hybrid_search.py` (uses default `ChunkedSemanticSearch()`) |

- Neither `cli/semantic_search_cli.py` nor `cli/hybrid_search_cli.py` overrides the default model.
- Check loaded model details and max sequence length anytime with `python cli/semantic_search_cli.py verify`.

### LLM Integration Summary

| Component | Provider / Base URL | Model | Auth Env Var | Supported Modes |
|---|---|---|---|---|
| `enhance_query()` (`cli/hybrid_search.py`) | OpenRouter (`https://openrouter.ai/api/v1`) via `openai.OpenAI` | `openrouter/free` | `OPENROUTER_API_KEY` (via `python-dotenv`) | `"spell"`, `"rewrite"`, `"expand"` |
| `cli/test_llm.py` | OpenRouter (`https://openrouter.ai/api/v1`) via `openai.OpenAI` | `openrouter/free` | `OPENROUTER_API_KEY` (via `python-dotenv`) | Standalone connectivity & token-usage test |

## 2. Attributes, Data Structures & Examples

### `SemanticSearch` (`cli/semantic_search.py`)

#### `self.model` (`SentenceTransformer`)
- **What it is:** The loaded embedding model (defaults to `"all-MiniLM-L6-v2"`).
- **How it's used:** Turns any string or list of strings into dense **384-dimensional** float vectors (`self.model.encode(...)`).
- **Example:**
  ```python
  self.model.encode(["movie about dreams"])[0]
  # array([-0.0312, 0.0487, -0.0159, ..., 0.0214], dtype=float32)  # shape: (384,)
  ```

#### `self.documents` (`list[dict[str, Any]] | None`)
- **What it is:** A **0-indexed list** of all movie dictionaries loaded from `data/movies.json` (5,000 items, indices `0..4999`).
- **How it's populated:** Set in `build_embeddings`, `load_or_create_embeddings`, `build_chunk_embeddings`, and `load_or_create_chunk_embeddings`.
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
      # ... 5,000 movie dicts total (index 0 -> id 1, ..., index 4999 -> id 5000)
  ]
  ```

#### `self.document_map` (`dict[int, dict[str, Any]]`)
- **What it is:** An **O(1) lookup dictionary** mapping each movie's `"id"` (1-based: `1..5000`) to its full movie dictionary.
- **Why it exists alongside `self.documents`:** `self.documents` is positional (0-based), whereas metadata and inverted indexes reference movies by their `"id"` (1-based). Using `self.document_map[movie_id]` avoids off-by-one bugs and works even if IDs are ever non-contiguous.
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
      # ... up to 5000
  }

  # Compare:
  self.documents[0]["title"]     # "Kaakha..Kaakha: The Police" (0-based list index)
  self.document_map[1]["title"]  # "Kaakha..Kaakha: The Police" (movie ID lookup)
  ```

#### `self.embeddings` (`np.ndarray | None`)
- **What it is:** A 2D NumPy array of **document-level vectors**, one row per movie, encoded from `f"{title}: {description}"`.
- **Shape:** `(N_docs, 384)` — for 5,000 movies, shape is `(5000, 384)`.
- **Invariant:** Row `i` (`self.embeddings[i]`) corresponds directly to `self.documents[i]`.
- **Example:**
  ```python
  self.embeddings = np.array([
      [-0.0412,  0.0821, -0.0134, ...,  0.0520],  # row 0 -> self.documents[0] (id: 1)
      [ 0.0195, -0.0640,  0.0311, ..., -0.0087],  # row 1 -> self.documents[1] (id: 2)
      # ... 5,000 rows total
  ], dtype=np.float32)
  ```

---

### `ChunkedSemanticSearch(SemanticSearch)` (`cli/semantic_search.py`)

Inherits `self.model`, `self.documents`, `self.document_map`, and `self.embeddings` (unused during chunked search), and adds two chunk-specific parallel attributes:

#### `self.chunk_embeddings` (`np.ndarray | None`)
- **What it is:** A 2D NumPy array of **chunk-level vectors**, where each row is the embedding of one 4-sentence chunk (with 1-sentence overlap) from a movie's `description`.
- **Shape:** `(total_chunks, 384)` — much taller than `self.embeddings` because a single movie typically produces multiple chunks.
- **Example:**
  ```python
  self.chunk_embeddings = np.array([
      [-0.0221,  0.0614, ...,  0.0189],  # row 0 -> movie id 1, chunk 0 (sentences 0..3)
      [-0.0108,  0.0752, ...,  0.0310],  # row 1 -> movie id 1, chunk 1 (sentences 3..6)
      [ 0.0045, -0.0419, ..., -0.0204],  # row 2 -> movie id 1, chunk 2 (sentences 6..9)
      [ 0.0332, -0.0588, ...,  0.0091],  # row 3 -> movie id 2, chunk 0 (sentences 0..3)
      # ... total_chunks rows
  ], dtype=np.float32)
  ```

#### `self.chunk_metadata` (`list[dict[str, Any]] | None`)
- **What it is:** A **parallel list** of length `total_chunks` that records which movie and chunk position each row in `self.chunk_embeddings` came from.
- **In-memory vs. on-disk:**
  - **In memory (`self.chunk_metadata`):** just the list of chunk dicts.
  - **On disk (`cache/chunk_metadata.json`):** wrapped in `{"chunks": [...], "total_chunks": N}`.
- **Example:**
  ```python
  self.chunk_metadata = [
      {"movie_idx": 1, "chunk_idx": 0, "total_chunks": 3},  # aligns with chunk_embeddings[0]
      {"movie_idx": 1, "chunk_idx": 1, "total_chunks": 3},  # aligns with chunk_embeddings[1]
      {"movie_idx": 1, "chunk_idx": 2, "total_chunks": 3},  # aligns with chunk_embeddings[2]
      {"movie_idx": 2, "chunk_idx": 0, "total_chunks": 5},  # aligns with chunk_embeddings[3]
      # ...
  ]
  ```
- **Note on `"movie_idx"`:** Despite its name, `"movie_idx"` stores `document["id"]` (1-based movie ID), **not** a 0-based list index.

#### How the chunked attributes connect during `search_chunks(query, limit)`
```text
chunk_embeddings[i]  ──(same index i)──▶  chunk_metadata[i]
  (vector for 1 chunk)                      {"movie_idx": 42, "chunk_idx": 2, ...}
                                                   │
                                      document_map[42]
                                                   ▼
                                     {"id": 42, "title": "...", "description": "..."}
```
1. Score `query_embedding` against every row `chunk_embeddings[i]`.
2. Look up `movie_id = chunk_metadata[i]["movie_idx"]` and keep the **highest** chunk score seen for each `movie_id`.
3. Sort movies by their best chunk score and fetch movie details via `self.document_map[movie_id]`.

---

### `InvertedIndex` (`cli/lib/keyword_search.py`)

For comparison, the keyword engine uses four parallel structures (all pickled in `CACHE_DIR`):

- **`self.index`** (`defaultdict[str, set[int]]`) — stemmed token → set of movie IDs containing it:
  ```python
  {"dream": {1, 7, 12}, "heist": {1, 45}}
  ```
- **`self.docmap`** (`dict[int, dict]`) — movie ID → full movie dict (same structure as `SemanticSearch.document_map`):
  ```python
  {1: {"id": 1, "title": "...", "description": "..."}}
  ```
- **`self.term_frequencies`** (`defaultdict[int, Counter]`) — movie ID → count of each stemmed token in that movie:
  ```python
  {1: Counter({"polic": 4, "maya": 7, "gang": 5})}
  ```
- **`self.doc_lengths`** (`dict[int, int]`) — movie ID → total number of tokens in that movie (used for BM25 length normalization):
  ```python
  {1: 312, 2: 485}
  ```

---

### `HybridSearch` (`cli/hybrid_search.py`)

Composes both engines inside one search coordinator:

- **`self.documents`** (`list[dict]`) — movie records passed at initialization.
- **`self.semantic_search`** (`ChunkedSemanticSearch`) — initialized with default `all-MiniLM-L6-v2` and immediately loads or builds `chunk_embeddings.npy` + `chunk_metadata.json`.
- **`self.idx`** (`InvertedIndex`) — automatically calls `self.idx.build()` and `self.idx.save()` if `cache/index.pkl` does not exist yet; `_bm25_search()` reloads from disk before running `bm25_search()`.

#### Return Schemas

- **`weighted_search(query, alpha, limit=5)`** → `list[dict]`:
  Fetches `limit * 500` candidates from both BM25 and `search_chunks()`, min-max normalizes both score lists via `normalize_scores()`, merges by `doc_id`, scores with `hybrid_score(bm25, semantic, alpha)`, and returns top `limit` descending:
  ```python
  {
      "id": 1,
      "title": "Inception",
      "document": "A thief who steals corporate secrets...",  # truncated to 100 chars
      "bm25_score": 1.0,                                      # normalized [0.0, 1.0]
      "semantic_score": 0.884,                                # normalized [0.0, 1.0]
      "hybrid_score": 0.942,                                  # alpha*bm25 + (1-alpha)*semantic
  }
  ```

- **`rrf_search(query, k=60, limit=10)`** → `list[dict]`:
  Fetches `limit * 500` candidates from both engines, skips BM25 documents with `bm25_score <= 0`, sums `rrf_score(rank, k)` across whichever engines ranked each `doc_id`, and returns top `limit` descending:
  ```python
  {
      "id": 1,
      "title": "Inception",
      "document": "A thief who steals corporate secrets...",  # truncated to 100 chars
      "bm25_rank": 1,       # 1-based int, or None if absent from BM25 matches
      "semantic_rank": 2,   # 1-based int, or None if absent from semantic results
      "rrf_score": 0.0325,  # sum of 1 / (k + rank)
  }
  ```

---

### Complete Method & Function Reference

#### `cli/lib/search_utils.py`
| Symbol | Signature | Description |
|---|---|---|
| `load_stopwords` | `() -> list[str]` | Loads and deduplicates stopwords from `data/stopwords.txt`. |
| `load_movies` | `() -> list[dict]` | Loads the `movies` array from `data/movies.json`. |

#### `cli/lib/keyword_search.py`
| Class / Scope | Symbol | Signature | Description |
|---|---|---|---|
| Module | `preprocess_text` | `(text: str) -> str` | Lowercases text and strips ASCII punctuation. |
| Module | `tokenize_text` | `(text: str) -> list[str]` | Runs preprocess → split → remove stopwords → `PorterStemmer`. |
| Module | `has_matching_tokens` | `(query_tokens: list[str], title_tokens: list[str]) -> bool` | Substring token match check between two token lists. |
| Module | `build_command` | `() -> None` | Builds and saves the inverted index to `CACHE_DIR`. |
| Module | `search_command` | `(query: str, limit: int = DEFAULT_SEARCH_LIMIT) -> list[dict]` | Unranked inverted-index token lookup returning up to `limit` movie dicts. |
| Module | `tf_command` / `idf_command` / `tf_idf_command` | `(doc_id, term)` / `(term)` | CLI wrappers loading `InvertedIndex` and computing TF, IDF, or TF-IDF. |
| Module | `bm25_idf_command` / `bm25_tf_command` | `(term)` / `(doc_id, term)` | CLI wrappers computing BM25 IDF and BM25 TF components. |
| Module | `bm25_search_command` | `(query, limit=DEFAULT_SEARCH_LIMIT)` | CLI wrapper running full BM25 ranked search. |
| `InvertedIndex` | `build` / `save` / `load` | `() -> None` | Builds from `movies.json` and pickles/loads `index`, `docmap`, `term_frequencies`, `doc_lengths`. |
| `InvertedIndex` | `get_documents` | `(term: str) -> list[int]` | Returns sorted doc IDs containing the first tokenized term. |
| `InvertedIndex` | `get_tf` / `get_idf` / `get_tf_idf` | `(doc_id, term)` / `(term)` | Classic TF, smoothed IDF, and TF-IDF scoring (requires single-token term). |
| `InvertedIndex` | `get_bm25_idf` / `get_bm25_tf` / `bm25` | `(term)` / `(doc_id, term, k1=1.5, b=0.75)` | Okapi BM25 IDF, length-normalized saturated TF, and combined single-term BM25 score. |
| `InvertedIndex` | `bm25_search` | `(query: str, limit: int)` | Scores corpus documents across all query tokens and returns top `limit` `(doc_id, movie_dict, score)` tuples. |

#### `cli/semantic_search.py`
| Class / Scope | Symbol | Signature | Description |
|---|---|---|---|
| `SemanticSearch` | `generate_embedding` | `(text: str) -> np.ndarray` | Encodes a non-empty string to a 384-dim vector (`ValueError` on empty/whitespace). |
| `SemanticSearch` | `build_embeddings` | `(documents: list[dict]) -> np.ndarray` | Encodes `"<title>: <description>"` for all movies and saves `cache/movie_embeddings.npy`. |
| `SemanticSearch` | `load_or_create_embeddings` | `(documents: list[dict]) -> np.ndarray` | Loads cached embeddings if row count matches `len(documents)`; otherwise rebuilds. |
| `SemanticSearch` | `search` | `(query: str, limit: int) -> list[tuple[dict, float]]` | Ranks documents by cosine similarity and returns top `limit` `(doc, score)` tuples. |
| `ChunkedSemanticSearch` | `build_chunk_embeddings` | `(documents: list[dict]) -> np.ndarray` | Chunks descriptions (`max_chunk_size=4, overlap=1`), embeds chunks, and writes `chunk_embeddings.npy` + `chunk_metadata.json`. |
| `ChunkedSemanticSearch` | `load_or_create_chunk_embeddings` | `(documents: list[dict]) -> np.ndarray` | Loads cached chunk vectors + metadata when both exist; otherwise rebuilds. |
| `ChunkedSemanticSearch` | `search_chunks` | `(query: str, limit: int = 10) -> list[dict[str, Any]]` | Scores every chunk, aggregates max score per movie ID, and resolves movies via `document_map`. |
| Module | `cosine_similarity` | `(vec1: np.ndarray, vec2: np.ndarray) -> float` | Computes cosine similarity in `[-1.0, 1.0]` (returns `0.0` for zero vectors). |
| Module | `chunking_command` | `(text: str, chunk_size: int, overlap: int) -> list[str]` | Fixed-size sliding-window word chunking. |
| Module | `semantic_chunk` | `(text: str, max_chunk_size: int, overlap: int) -> list[str]` | Sentence-boundary regex chunking (`(?<=[.!?])\s+`) with bounds validation. |
| Module | `verify_model` / `embed_text` / `verify_embedding` / `embed_query` / `search_command` / `embed_chunks` | CLI helper wrappers | High-level helper functions invoked by `cli/semantic_search_cli.py`. |

#### `cli/hybrid_search.py`
| Class / Scope | Symbol | Signature | Description |
|---|---|---|---|
| `HybridSearch` | `__init__` | `(documents: list[dict]) -> None` | Loads/creates chunk embeddings and auto-builds/saves `InvertedIndex` if missing. |
| `HybridSearch` | `_bm25_search` | `(query: str, limit: int) -> list[tuple[int, dict, float]]` | Loads `InvertedIndex` and executes `bm25_search(query, limit)`. |
| `HybridSearch` | `weighted_search` | `(query: str, alpha: float, limit: int = 5) -> list[dict]` | Min-max normalizes BM25 & semantic scores and ranks by `hybrid_score`. |
| `HybridSearch` | `rrf_search` | `(query: str, k: int = 60, limit: int = 10) -> list[dict]` | Fuses BM25 (skipping `bm25_score <= 0`) and chunked semantic ranks using RRF. |
| Module | `normalize_scores` | `(scores: list[float]) -> list[float]` | Min-max normalizes scores to `[0.0, 1.0]` (`[]` if empty, `[1.0, ...]` if uniform). |
| Module | `hybrid_score` | `(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float` | Computes `alpha * bm25_score + (1 - alpha) * semantic_score`. |
| Module | `rrf_score` | `(rank: int, k: int = 60) -> float` | Computes `1 / (k + rank)`. |
| Module | `enhance_query` | `(query: str, method: str) -> str \| None` | Calls OpenRouter (`openrouter/free`) via `OpenAI` client to enhance a query with `"spell"`, `"rewrite"`, or `"expand"`. Raises `RuntimeError` if `OPENROUTER_API_KEY` is missing. |

## 3. Cache Inventory

| Engine | Files | Location | Rebuilt when… |
|---|---|---|---|
| Keyword | `index.pkl`, `docmap.pkl`, `term_frequencies.pkl`, `doc_lengths.pkl` | Repo root `cache/` (`CACHE_DIR`) | `keyword_search_cli.py build` (or auto-built by `HybridSearch.__init__` if `index.pkl` is missing) |
| Semantic (doc) | `movie_embeddings.npy` | Repo root `cache/` (`CACHE_DIR`) | File missing or row count ≠ `len(documents)` |
| Semantic (chunk) | `chunk_embeddings.npy`, `chunk_metadata.json` | Repo root `cache/` (`CACHE_DIR`) | Either file is missing (triggered via `embed-chunks`, `search-chunked`, or `HybridSearch`) |

## 4. CLI → Code Wiring

### Keyword CLI (`cli/keyword_search_cli.py`)

| Subcommand | Arguments | Calls | Uses |
|---|---|---|---|
| `build` | *(none)* | `build_command()` | `InvertedIndex.build()` + `save()` |
| `search` | `query` | `search_command()` | `InvertedIndex.get_documents()` |
| `tf` | `doc_id term` | `tf_command()` | `InvertedIndex.get_tf()` |
| `idf` | `term` | `idf_command()` | `InvertedIndex.get_idf()` |
| `tfidf` | `doc_id term` | `tf_idf_command()` | `InvertedIndex.get_tf_idf()` |
| `bm25idf` | `term` | `bm25_idf_command()` | `InvertedIndex.get_bm25_idf()` |
| `bm25tf` | `doc_id term [k1] [b]` | `bm25_tf_command()` | `InvertedIndex.get_bm25_tf()` |
| `bm25search` | `query [limit]` | `bm25_search_command()` | `InvertedIndex.bm25_search()` |

### Semantic CLI (`cli/semantic_search_cli.py`)

| Subcommand | Arguments | Calls | Uses |
|---|---|---|---|
| `verify` | *(none)* | `verify_model()` | `SemanticSearch` |
| `embed_text` / `embed_query` | `text` / `query` | `embed_text()` / `embed_query()` | `SemanticSearch.generate_embedding()` |
| `verify_embeddings` | *(none)* | `verify_embedding()` | `SemanticSearch.load_or_create_embeddings()` |
| `search` | `query [--limit N]` | `search_command()` | `SemanticSearch.search()` |
| `chunk` / `semantic-chunk` | `text [--chunk-size/--max-chunk-size] [--overlap]` | `chunking_command()` / `semantic_chunk()` | Standalone chunking helpers |
| `embed-chunks` | *(none)* | `embed_chunks()` | `ChunkedSemanticSearch.load_or_create_chunk_embeddings()` |
| `search-chunked` | `query [--limit N]` | Inline in `semantic_search_cli.py` | `ChunkedSemanticSearch.search_chunks()` |

### Hybrid CLI (`cli/hybrid_search_cli.py`)

| Subcommand | Arguments | Calls | Uses |
|---|---|---|---|
| `normalize` | `[scores ...]` | `normalize_scores()` | Min-max score normalization |
| `weighted-search` | `query [--alpha F] [--limit N]` | `HybridSearch.weighted_search()` | `InvertedIndex.bm25_search()` + `ChunkedSemanticSearch.search_chunks()` + `normalize_scores()` + `hybrid_score()` |
| `rrf-search` | `query [--k N] [--limit N] [--enhance {spell,rewrite,expand}]` | `enhance_query()` (optional) + `HybridSearch.rrf_search()` | OpenRouter LLM (`openrouter/free`) + `InvertedIndex.bm25_search()` + `ChunkedSemanticSearch.search_chunks()` + `rrf_score()` |

## 5. Corrections & Fix Log

Chronological log of fixes and code corrections with before/after snippets and under-the-hood explanations.

---

### [2026-12-19 18:51 +01:00] Relative Import Fix in `cli/hybrid_search.py`

#### What went wrong (Before)
```python
# Before (cli/hybrid_search.py)
from .lib.keyword_search import InvertedIndex
from .semantic_search import ChunkedSemanticSearch
```

Running `uv run cli/hybrid_search_cli.py normalize 0.5 1.0` (or `python cli/hybrid_search_cli.py ...`) raised:
```text
ImportError: attempted relative import with no known parent package
```

#### Why this happens (Under the Hood)
When you execute a Python file directly as a script, Python resolves imports using `sys.path` and each module's `__package__` attribute:

1. **Script directory goes on `sys.path`:** Running `cli/hybrid_search_cli.py` adds `cli/` to `sys.path[0]`.
2. **Sibling modules load as top-level modules:** When `hybrid_search_cli.py` runs `from hybrid_search import normalize_scores`, Python finds `cli/hybrid_search.py` directly on `sys.path` and loads it with:
   - `__name__ == "hybrid_search"`
   - `__package__ == ""` *(no parent package)*
3. **Relative imports require a non-empty `__package__`:** A leading dot (`.` in `from .lib...` or `from .semantic_search...`) tells Python *"start from this module's `__package__` and look inside it."* Because `__package__` is `""`, Python has no parent package to resolve against and immediately raises `ImportError`.
4. **Why the leading dots existed originally:** Relative imports like `from .keyword_search import ...` assume all library modules live together inside a package directory (such as `cli/lib/`, which has `__init__.py`) and are imported via that package (`from lib.hybrid_search import ...`), which sets `__package__ == "lib"`. In this repo, `keyword_search.py` lives in `cli/lib/` while `semantic_search.py` and `hybrid_search.py` live directly in `cli/`.

#### How it was fixed (After)
```python
# After (cli/hybrid_search.py)
from lib.keyword_search import InvertedIndex
from semantic_search import ChunkedSemanticSearch
```

#### Why this works
- Removing the leading dots switches from **relative** to **absolute** imports rooted at `sys.path` (`cli/`):
  - `lib.keyword_search` resolves to `cli/lib/keyword_search.py` (via the `lib` package).
  - `semantic_search` resolves to `cli/semantic_search.py` (sibling module in `cli/`).
- This matches the exact import pattern already used across `cli/keyword_search_cli.py`, `cli/semantic_search.py`, and `cli/semantic_search_cli.py`.

#### Key Takeaway (Import Rule for This Repo)
| Target module location | Import statement to use |
|---|---|
| Inside `cli/lib/` (e.g., `keyword_search.py`, `search_utils.py`) | `from lib.<module> import ...` |
| Directly inside `cli/` (e.g., `semantic_search.py`, `hybrid_search.py`) | `from <module> import ...` |

*(If all engine modules are ever moved into `cli/lib/`, relative imports like `from .keyword_search import ...` would work as long as CLI scripts import them through `from lib.<module> import ...`.)*

---

### [2026-12-19 19:54 +01:00] Return Type Hint & Docstring Fix in `ChunkedSemanticSearch.search_chunks` (`cli/semantic_search.py`)

#### What went wrong (Before)
```python
# Before (cli/semantic_search.py)
def search_chunks(self, query: str, limit: int=10) -> list[tuple[dict[str, Any], float]]:
    """...
    Returns:
        List of ``(document, similarity_score)`` tuples sorted in descending
        order of cosine similarity, truncated to ``limit``.
    """
    ...
    results.append({
        "id": movie_idx,
        "title": movie["title"],
        "document": movie["description"][:100],
        "score": round(score, 3),
    })
    return results
```

#### Why this happened (Under the Hood)
1. **Copy-paste drift from parent class:** `SemanticSearch.search()` genuinely returns `list[tuple[dict[str, Any], float]]` (a list of `(movie_dict, cosine_score)` tuples). When `ChunkedSemanticSearch.search_chunks()` was written and documented, its return annotation and `Returns:` docstring were carried over from `SemanticSearch.search()`, even though the method body builds a list of dictionaries instead.
2. **Why Python didn't catch it at runtime:** Python treats type annotations as metadata (`__annotations__`) and does **not** enforce them during execution. As a result, misleading annotations silently stay valid at runtime until a caller (such as `HybridSearch.weighted_search()`) tries to unpack `(doc, score)` tuples from `search_chunks()` and hits a runtime error or confusion.

#### How it was fixed (After)
```python
# After (cli/semantic_search.py)
def search_chunks(self, query: str, limit: int = 10) -> list[dict[str, Any]]:
    """Rank chunked documents by cosine similarity to a natural-language query.

    Args:
        query: Search query string.
        limit: Maximum number of top-scoring results to return.

    Returns:
        List of result dicts sorted in descending order of best-chunk cosine
        similarity, truncated to ``limit``. Each dict contains:
        ``{"id": int, "title": str, "document": str, "score": float}``,
        where ``document`` is the first 100 characters of the description
        and ``score`` is rounded to 3 decimal places.
    """
```

#### Why this works & Key Takeaway
- The type signature (`list[dict[str, Any]]`) and docstring now accurately describe the runtime contract (`{"id", "title", "document", "score"}`), so editors, type checkers, and downstream callers like `HybridSearch.weighted_search()` immediately see how to access `res["id"]` and `res["score"]` without inspecting the function body.
- **Note for hybrid search callers:** `InvertedIndex.bm25_search()` returns a list of 3-tuples `(doc_id, doc_dict, score)`, whereas `ChunkedSemanticSearch.search_chunks()` returns a list of dicts `{"id", "title", "document", "score"}` — keeping each method's type hint truthful prevents unpacking bugs when fusing both result sets.

---

### [2026-12-19 21:26 +01:00] Sorting Hybrid Results Descending: `sorted()` vs `.sort()` (`cli/hybrid_search.py`)

#### Context & Common Traps (Before)
In `HybridSearch.weighted_search()`, fused documents live in a dictionary `combined` keyed by `doc_id`, where each value has a `"hybrid_score"`. Two common traps arise when trying to sort it:
```python
# Trap 1: AttributeError — dicts have no .sort() method
combined.sort(key=lambda x: x["hybrid_score"], reverse=True)

# Trap 2: Returns None — list.sort() mutates in place and returns None
results = list(combined.values())
return results.sort(key=lambda x: x["hybrid_score"], reverse=True)  # returns None!
```

#### Why this happens (Under the Hood: `sorted()` vs `.sort()`)
Python provides two sorting APIs with distinct contracts:

| Feature | `sorted(iterable, ...)` | `my_list.sort(...)` |
|---|---|---|
| **Type** | Built-in function | `list` method only |
| **Accepts** | Any iterable (`dict.values()`, `dict.items()`, tuples, sets, lists) | Only `list` objects |
| **Mutates original?** | **No** — leaves the original collection untouched | **Yes** — reorders the list in place |
| **Return value** | A **new sorted `list`** | `None` |

- **Shallow-copy detail (for curiosity):** `sorted(combined.values(), ...)` creates a brand-new `list` in sorted order without modifying `combined` itself, while the dicts inside the new list still reference the same dict objects stored in `combined`.
- **`reverse=True`** sorts from highest to lowest (descending), and **`key=lambda x: x["hybrid_score"]`** tells Timsort which value to compare for each dict.

#### How it was implemented (After)
```python
# After (cli/hybrid_search.py — HybridSearch.weighted_search)
sorted_results = sorted(
    combined.values(),
    key=lambda x: x["hybrid_score"],
    reverse=True,
)
return sorted_results[:limit]
```

*(Equivalent in-place alternative using `.sort()`:)*
```python
results = list(combined.values())
results.sort(key=lambda x: x["hybrid_score"], reverse=True)
return results[:limit]
```

#### Key Takeaway
- Reach for **`sorted()`** when sorting non-list iterables (like `dict.values()` / `dict.items()`) or whenever you want a new sorted list without mutating the original.
- Reach for **`.sort()`** only when you already have a `list`, want to sort it in place to avoid allocating a second list, and remember never to assign/return its `None` return value.

---

### [2026-12-20 15:38 +01:00] `argparse` Optional Flags & `nargs="?"` (`cli/hybrid_search_cli.py`)

#### What went wrong (Before)
```python
# Before (cli/hybrid_search_cli.py)
weighted_search_parser.add_argument("alpha", type=float, default=0.5, help="Weight for semantic search")
weighted_search_parser.add_argument("--limit", type=int, nargs="?", default=5, help="Maximum number of results to return")
```

Two subtle `argparse` pitfalls existed here:
1. **Positional `"alpha"` ignored `default=0.5`:** Without a `--` prefix (or `nargs="?"`), `"alpha"` is a mandatory positional argument, so omitting it or passing `--alpha 0.5` failed.
2. **`--limit` with `nargs="?"` silently allowed `None`:** Running `weighted-search "love" --limit` (with no number) did not raise a CLI error — it set `args.limit = None`, which then crashed inside `weighted_search()` at `limit * 500` with `TypeError: unsupported operand type(s) for *: 'NoneType' and 'int'`.

#### Why this happens (Under the Hood: How `nargs` Works)
`nargs` stands for **"number of arguments"** (how many values an argument consumes), and behaves differently on positional args vs `--` flags:

| `nargs` value | Values consumed | Positional (`"query"`) | Optional flag (`"--limit"`) |
|---|---|---|---|
| *(omitted)* | **Exactly 1** | Required (must pass 1 value) | Flag is optional (`default` if omitted); **if passed**, 1 value is required (`--limit 5`) |
| `nargs="?"` | **0 or 1** | Makes the positional optional (`default` if omitted) | Flag is optional (`default` if omitted); if passed with **no value**, assigns `const` (which defaults to `None`) |
| `nargs="*"` | **0 or more** (`list`) | Accepts 0+ values (e.g., `scores` in `normalize`) | Accepts 0+ values after the flag |
| `nargs="+"` | **1 or more** (`list`) | Requires at least 1 value | If passed, requires at least 1 value |
| `nargs=N` | **Exactly `N`** (`list`) | Requires exactly `N` values | If passed, requires exactly `N` values |

- The `--` prefix **already** makes a flag optional — adding `nargs="?"` to `--limit` does *not* mean "the flag is optional"; it means "the **value after** `--limit` is optional." Unless you explicitly set `const=<value>`, `argparse` falls back to `const=None`.

#### Recommended Pattern (After)
```python
# After (cli/hybrid_search_cli.py)
weighted_search_parser.add_argument(
    "--alpha",
    type=float,
    default=0.5,
    help="Weight for BM25 keyword search (0.0 to 1.0)",
)
weighted_search_parser.add_argument(
    "--limit",
    type=int,
    default=5,
    help="Maximum number of results to return",
)
```

#### Why this works & Key Takeaway
- Omitting `nargs` on `--alpha` and `--limit` gives the exact behavior expected for value flags:
  - Flag omitted → uses `default` (`0.5` / `5`).
  - Flag provided with value (`--limit 10`) → parses as `10`.
  - Flag provided without value (`--limit`) → `argparse` rejects it immediately with `error: argument --limit: expected one argument` instead of crashing downstream with `NoneType`.
- Reserve `nargs="?"` for **optional positional arguments** (like `k1`/`b` in `cli/keyword_search_cli.py`), or for flags where you explicitly pair it with `const=...`.

---

### [2026-12-20 15:40 +01:00] `weighted_search` Type, Consistency & Hygiene Fixes (`cli/hybrid_search.py` & `cli/hybrid_search_cli.py`)

#### What went wrong (Before)
```python
# Before (cli/hybrid_search.py)
def _bm25_search(self, query: str, limit: int) -> list[dict]:
    ...

def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
    BM25_results = self._bm25_search(query, limit*500)
    ...
    for item in semantic_results:
        semantic_scores.append(item["score"])  # np.float32 leaks into normalized & hybrid scores
    ...
    # BM25-only branch stored full description while semantic branch stored [:100]:
    combined[doc_id] = {
        "title": result[1]["title"],
        "document": result[1]["description"],
        ...
    }
    for id, content in combined.items():       # shadows Python's built-in id()
        content["id"] = id
        ...
```
```python
# Before (cli/hybrid_search_cli.py)
weighted_search_parser.add_argument("--limit", type=int, nargs="?", default=5, help="Maximum number of results to return")
```

#### Why this matters (Under the Hood)
1. **Truthful type hint on `_bm25_search`:** `InvertedIndex.bm25_search()` returns `(doc_id, movie_dict, score)` 3-tuples, not dicts. Annotating `list[tuple[int, dict, float]]` keeps the signature aligned with runtime behavior.
2. **Casting `float(item["score"])`:** `search_chunks()` produces `np.float32` scalars from NumPy cosine similarity. Left uncast, `normalized_semantic_scores` and `hybrid_score` stay NumPy scalar types (`np.float32`/`np.float64`), which print as `np.float32(...)` and fail `json.dumps()` if serialized later.
3. **Uniform `"document"` truncation (`[:100]`):** `search_chunks()` already slices descriptions to 100 characters, whereas `InvertedIndex.docmap` stores the full description. Truncating both branches to `[:100]` guarantees a uniform return shape regardless of which engine surfaced the document.
4. **Avoiding shadowing built-in `id` & PEP 8 naming:** Rebinding `id` as a loop variable hides Python's built-in `id()` inside that scope; renaming to `doc_id` and lowercasing `bm25_results` / `bm25_scores` / `normalized_bm25_scores` follows PEP 8.
5. **Removing `nargs="?"` from `--limit`:** Prevents `--limit` with no value from silently binding `args.limit = None` (see `[2026-12-20 15:38 +01:00]` above).

#### How it was fixed (After)
```python
# After (cli/hybrid_search.py)
def _bm25_search(self, query: str, limit: int) -> list[tuple[int, dict, float]]:
    self.idx.load()
    return self.idx.bm25_search(query, limit)

def weighted_search(self, query: str, alpha: float, limit: int = 5) -> list[dict]:
    bm25_results = self._bm25_search(query, limit * 500)
    semantic_results = self.semantic_search.search_chunks(query, limit * 500)

    bm25_scores = [score for _, _, score in bm25_results]
    semantic_scores = [float(item["score"]) for item in semantic_results]
    normalized_bm25_scores = normalize_scores(bm25_scores)
    normalized_semantic_scores = normalize_scores(semantic_scores)
    ...
    # BM25-only branch matches semantic branch truncation:
    "document": result[1]["description"][:100],
    ...
    for doc_id, content in combined.items():
        content["id"] = doc_id
        content["hybrid_score"] = hybrid_score(content["bm25_score"], content["semantic_score"], alpha)
```
```python
# After (cli/hybrid_search_cli.py)
weighted_search_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results to return")
```

#### Key Takeaway
- Convert NumPy scalars at boundaries (`float(...)`) so downstream dicts stay plain Python types.
- Keep merged records from heterogeneous search engines (BM25 tuples vs semantic dicts) normalized to the exact same field shapes before returning.

---

### [2026-12-20 15:45 +01:00] Removed Redundant `[:100]` Truncation in `cli/hybrid_search_cli.py`

#### What went wrong (Before)
```python
# Before (cli/hybrid_search_cli.py)
print(f"{i}. {res['title']}\n Hybrid Score: {res['hybrid_score']:.3f}\n BM25: {res['bm25_score']:.3f} Semantic: {res['semantic_score']:.3f}\n {res['document'][:100]}...")
```

#### Why this was redundant (Under the Hood)
- Both branches inside `HybridSearch.weighted_search()` (`cli/hybrid_search.py`) already return `"document"` truncated to 100 characters (the semantic branch inherits `movie["description"][:100]` from `ChunkedSemanticSearch.search_chunks()`, and the BM25-only branch slices `result[1]["description"][:100]`).
- Slicing `[:100]` a second time in the CLI was a no-op and split the truncation responsibility across two layers (unlike `cli/semantic_search_cli.py`, which prints `{content['document']}...` directly).

#### How it was fixed (After)
```python
# After (cli/hybrid_search_cli.py)
print(f"{i}. {res['title']}\n Hybrid Score: {res['hybrid_score']:.3f}\n BM25: {res['bm25_score']:.3f} Semantic: {res['semantic_score']:.3f}\n {res['document']}...")
```

#### Key Takeaway
- Truncate in **one** layer, not two: either keep previews truncated in the search layer and print `{res['document']}...` in the CLI, or return full descriptions from the search layer and slice only at display time (useful later if an LLM RAG prompt needs the full description).

---

### [2026-12-21 09:08 +01:00] RRF Hybrid Search Bug Fixes & Schema Consistency (`cli/hybrid_search.py` & `cli/hybrid_search_cli.py`)

#### What went wrong (Before)
```python
# Before (cli/hybrid_search.py)
def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
    ...
    for rank, (doc_id, doc, bm25_score) in enumerate(bm25_results, start=1):
        combined[doc_id] = {
            "title": doc["title"],
            "document": doc["description"][:100],
            "bm25_rank": rank,
            "semantic_rank": 0.0,       # float sentinel, inconsistent with 0 below
            "rrf_score": rrf_score(rank, k),
        }
    for rank, result in enumerate(semantic_results, start=1):
        ...
        combined[doc_id] = {
            "title": result['title'],
            "document": result['document'][:100],  # redundant [:100]
            "bm25_rank": 0,             # int sentinel (looks higher than rank 1!)
            "semantic_rank": rank,
            "rrf_score": rrf_score(rank, k),
        }
```
```python
# Before (cli/hybrid_search_cli.py)
for i, res in enumerate(results, start=1):
                print(f"{i}. {res['title']}\n RRF Score: {res['rrf_score']:.3f}\n BM25 Rank: {res['bm25_score']:.3f} Semantic: {res['semantic_score']:.3f}\n {res['document']}...")
```

#### Why this happened (Under the Hood)
1. **CLI `KeyError` & float formatting on ranks:** `rrf_search()` outputs `"bm25_rank"` and `"semantic_rank"` (integers or `None`), not `"bm25_score"` / `"semantic_score"`. Accessing the wrong keys crashed immediately, and formatting ranks with `:.3f` turned integer ranks into floats (or raised `TypeError` on `None`).
2. **Zero-score BM25 documents hijacking RRF ranks:** `InvertedIndex.bm25_search()` iterates over all 5,000 documents in `self.docmap`, assigning `0.0` to documents with zero keyword matches. With `limit * 500` (`5000` when `limit=10`), *every* movie is returned. If a query only matched 2 movies in BM25, movie `id=1` (with `bm25_score == 0.0`) still received **rank 3** and a huge bogus RRF boost `1 / (60 + 3) = 0.0159` — outranking a genuine semantic rank #4 match (`1 / 64 = 0.0156`) despite having zero keyword overlap.
3. **Ambiguous missing-rank sentinels (`0.0` vs `0`) & missing `"id"`:** Using `0.0` in one branch and `0` in the other mixes types and makes absent documents look like rank 0 (better than rank 1). `None` unambiguously represents "not ranked by this engine." Adding `"id": doc_id` aligns `rrf_search()`'s return schema with `weighted_search()`.
4. **Missing default `k=60` & redundant `[:100]`:** Giving `rrf_search()` a default `k: int = 60` matches `rrf_score()` and `--k`, and `result["document"]` from `search_chunks()` is already truncated to 100 chars.

#### How it was fixed (After)
```python
# After (cli/hybrid_search.py)
def rrf_search(self, query: str, k: int = 60, limit: int = 10) -> list[dict]:
    bm25_results = self._bm25_search(query, limit * 500)
    semantic_results = self.semantic_search.search_chunks(query, limit * 500)

    combined = {}

    for rank, (doc_id, doc, bm25_score) in enumerate(bm25_results, start=1):
        if bm25_score <= 0:
            break
        combined[doc_id] = {
            "id": doc_id,
            "title": doc["title"],
            "document": doc["description"][:100],
            "bm25_rank": rank,
            "semantic_rank": None,
            "rrf_score": rrf_score(rank, k),
        }

    for rank, result in enumerate(semantic_results, start=1):
        doc_id = result["id"]
        if doc_id in combined:
            combined[doc_id]["semantic_rank"] = rank
            combined[doc_id]["rrf_score"] += rrf_score(rank, k)
        else:
            combined[doc_id] = {
                "id": doc_id,
                "title": result["title"],
                "document": result["document"],
                "bm25_rank": None,
                "semantic_rank": rank,
                "rrf_score": rrf_score(rank, k),
            }

    sorted_results = sorted(combined.values(), key=lambda x: x["rrf_score"], reverse=True)
    return sorted_results[:limit]
```
```python
# After (cli/hybrid_search_cli.py)
for i, res in enumerate(results, start=1):
    print(f"{i}. {res['title']}\n RRF Score: {res['rrf_score']:.3f}\n BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}\n {res['document']}...")
```

#### Why this works & Key Takeaway
- Because `bm25_results` is sorted descending, `if bm25_score <= 0: break` cleanly drops all non-matching documents in O(1) once real matches end, so RRF only awards BM25 rank credit to genuine keyword matches.
- Use `None` (never `0` or `0.0`) as the sentinel for missing ranks, and keep returned dict schemas (`"id"`, `"title"`, `"document"`, scores/ranks) consistent across `weighted_search()` and `rrf_search()`.

## 6. Status & Next Improvements

- **Recently completed** (see [`docs/chunked_search_review.md`](./chunked_search_review.md) for full before/after notes):
  - Implemented `ChunkedSemanticSearch.search_chunks()` and the `search-chunked` CLI command.
  - Fixed 1-based movie lookup (`document_map[movie_idx]`), unified all cache paths on `CACHE_DIR`, fixed stale-cache rebuild in `load_or_create_embeddings`, and hardened `semantic_chunk()` edge cases.
  - Implemented `normalize_scores()`, `hybrid_score()`, `rrf_score()`, `HybridSearch.weighted_search()`, `HybridSearch.rrf_search()`, and the `normalize` / `weighted-search` / `rrf-search` CLI commands in `cli/hybrid_search.py` and `cli/hybrid_search_cli.py`, with clean `argparse` flags, pure Python float scores, zero-score BM25 filtering for RRF, consistent 100-char document snippets, and accurate type hints.
  - Added LLM query enhancement (`enhance_query()` supporting `spell`, `rewrite`, and `expand`) via OpenRouter (`openrouter/free` with the `openai` SDK and `python-dotenv`), wired into `rrf-search --enhance`, along with the standalone `cli/test_llm.py` smoke test.
  - Corrected `ChunkedSemanticSearch.search_chunks()` return type hint (`list[dict[str, Any]]`) and docstring to match its actual dict output.
- **Optional next improvements:**
  1. Vectorize cosine similarity in `search_chunks()` using NumPy matrix multiplication for faster queries over large chunk sets.
  2. Round `search_chunks()` score to 4 decimals (`round(float(score), 4)`) to match CLI display precision.
  3. Validate `len(chunk_embeddings) == len(chunk_metadata)` when loading cached chunk files.
  4. Filter zero-score documents inside `InvertedIndex.bm25_search()` itself (so all callers skip non-matches automatically) and forward `args.k1`/`args.b` in `bm25_tf_command()`.
  5. Clean up unused imports in `cli/hybrid_search.py`, handle unknown `method` values in `enhance_query()` with a `ValueError`, and append expanded terms to the original query for `--enhance expand` (or adjust the prompt).
  6. Add cross-encoder/LLM reranking and final RAG answer generation on top of retrieved documents.
