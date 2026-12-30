# Architecture & Lessons Learned

Quick refresher for how the search engines, cache files, and CLI commands fit together—plus a comprehensive chronological log of reviews, bug fixes, and lessons learned.

## 1. Component & Class Map

- **Keyword engine** — `cli/lib/keyword_search.py`
  - `InvertedIndex`: tokenized/stemmed inverted index + TF, IDF, TF-IDF, and BM25 scoring.
  - Wired via `cli/keyword_search_cli.py`.
- **Semantic engine** — `cli/semantic_search.py`
  - `SemanticSearch`: embeds each movie as one vector (`"<title>: <description>"`) with `all-MiniLM-L6-v2` and ranks documents by cosine similarity.
  - `ChunkedSemanticSearch(SemanticSearch)`: inherits `all-MiniLM-L6-v2` (`model_name="all-MiniLM-L6-v2"`), splits each movie's `description` into overlapping 4-sentence chunks (`overlap=1`), and stores chunk vectors alongside parallel metadata.
  - Wired via `cli/semantic_search_cli.py`.
- **Hybrid engine, query enhancement & reranking** — `cli/hybrid_search.py`
  - `HybridSearch`: combines `InvertedIndex` (BM25) and `ChunkedSemanticSearch` (dense chunk embeddings using `all-MiniLM-L6-v2`) for weighted (`weighted_search`) and Reciprocal Rank Fusion (`rrf_search`) hybrid search.
  - Fusion helpers: `normalize_scores()` (min-max normalization to `[0.0, 1.0]`), `hybrid_score()` (`alpha * bm25 + (1 - alpha) * semantic`), and `rrf_score()` (`1 / (k + rank)`).
  - LLM query enhancement: `enhance_query(query, method)` supporting `"spell"`, `"rewrite"`, and `"expand"` via OpenRouter (`openrouter/free`) using the OpenAI Python SDK.
  - Stage 2 reranking: `rerank_results(query, results, rerank_method, limit)` supporting `"cross_encoder"` (local `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")` — offline, no API key), `"individual"` (pointwise 0–10 LLM scoring), and `"batch"` (listwise LLM JSON ID ranking with defensive `_parse_ranked_ids()` parsing).
  - Wired via `cli/hybrid_search_cli.py` (with `5x` candidate over-fetching when `--rerank-method` is active).
- **LLM smoke test** — `cli/test_llm.py`
  - Standalone script that loads `OPENROUTER_API_KEY` from `.env`, sends a test chat completion request to OpenRouter (`openrouter/free`), and prints the response plus prompt/completion token usage.
- **Shared utilities** — `cli/lib/search_utils.py`
  - `load_movies()`, `load_stopwords()`, BM25 defaults (`DEFAULT_SEARCH_LIMIT`, `BM25_K1`, `BM25_B`), `PROJECT_ROOT`, and `CACHE_DIR`.

### Local Neural Models Summary (Bi-Encoder & Cross-Encoder)

| Engine / Function | Role & Architecture | Model | Library / Class | Output Format | Where Configured |
|---|---|---|---|---|---|
| `SemanticSearch` | Stage 1 Bi-Encoder (doc-level) | `all-MiniLM-L6-v2` | `sentence-transformers` (`SentenceTransformer`) | `384`-dim dense vector | `cli/semantic_search.py` (`__init__(self, model="all-MiniLM-L6-v2")`) |
| `ChunkedSemanticSearch` | Stage 1 Bi-Encoder (chunk-level) | `all-MiniLM-L6-v2` | `sentence-transformers` (`SentenceTransformer`) | `384`-dim dense vector | `cli/semantic_search.py` (`__init__(self, model_name="all-MiniLM-L6-v2")`) |
| `HybridSearch` (semantic leg) | Stage 1 Bi-Encoder (inherited) | `all-MiniLM-L6-v2` | Inherited via `ChunkedSemanticSearch()` | `384`-dim dense vector | `cli/hybrid_search.py` (uses default `ChunkedSemanticSearch()`) |
| `rerank_results(..., "cross_encoder")` | Stage 2 Cross-Encoder (joint pair scoring) | `cross-encoder/ms-marco-TinyBERT-L2-v2` | `sentence-transformers` (`CrossEncoder`) | Single unbounded float logit (`(-∞, +∞)`) | `cli/hybrid_search.py` (`rerank_results`) |

- Neither `cli/semantic_search_cli.py` nor `cli/hybrid_search_cli.py` overrides the default models.
- All local neural models run **offline with no API key** (downloaded once from Hugging Face and cached locally by `sentence-transformers`).
- Check loaded bi-encoder details and max sequence length anytime with `python cli/semantic_search_cli.py verify`.

### LLM Integration Summary

| Component | Provider / Base URL | Model | Auth Env Var | Supported Modes |
|---|---|---|---|---|
| `enhance_query()` (`cli/hybrid_search.py`) | OpenRouter (`https://openrouter.ai/api/v1`) via `openai.OpenAI` | `openrouter/free` | `OPENROUTER_API_KEY` (via `python-dotenv`) | `"spell"`, `"rewrite"`, `"expand"` |
| `rerank_results()` (`cli/hybrid_search.py`) | OpenRouter (`https://openrouter.ai/api/v1`) via `openai.OpenAI` | `openrouter/free` | `OPENROUTER_API_KEY` (via `python-dotenv`) | `"individual"` (pointwise 0–10), `"batch"` (listwise JSON ID ranking) |
| `cli/test_llm.py` | OpenRouter (`https://openrouter.ai/api/v1`) via `openai.OpenAI` | `openrouter/free` | `OPENROUTER_API_KEY` (via `python-dotenv`) | Standalone connectivity & token-usage test |

- Note: `rerank_results(..., "cross_encoder")` bypasses OpenRouter completely and runs locally via `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")` with no API key required.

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
      "document": "A thief who steals corporate secrets...",  # full description from semantic leg; [:100] on BM25-only branch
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
      "document": "A thief who steals corporate secrets...",  # full movie description
      "bm25_rank": 1,       # 1-based int, or None if absent from BM25 matches
      "semantic_rank": 2,   # 1-based int, or None if absent from semantic results
      "rrf_score": 0.0325,  # sum of 1 / (k + rank)
  }
  ```

- **`rerank_results(query, results, rerank_method, limit)`** → `list[dict]`:
  Preserves every Stage 1 RRF field above and attaches one method-specific field before sorting and slicing to `limit`:
  - `rerank_method == "cross_encoder"` → adds `"cross_encoder_score": float` (unbounded raw logit from `cross-encoder/ms-marco-TinyBERT-L2-v2`; can be negative; higher = more relevant).
  - `rerank_method == "individual"` → adds `"rerank_score": float` (pointwise `0.0–10.0` LLM rating).
  - `rerank_method == "batch"` → adds `"rerank_rank": int` (contiguous `1..N` ordinal rank from listwise LLM JSON ID array, with automatic RRF fallback for omitted docs).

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
| Module | `_parse_ranked_ids` | `(raw_response: str) -> list[int]` | Defensively extracts an integer ID list from raw LLM output using flat bracket regex `r"\[[^\[\]]*\]"`, trailing-comma cleanup, `json.loads()`, and `bool`-safe `int()` conversion. |
| Module | `rerank_results` | `(query: str, results: list[dict], rerank_method: str, limit: int) -> list[dict]` | Reranks Stage 1 RRF candidates using `"cross_encoder"` (local `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")`, no API key), `"individual"` (pointwise 0–10 LLM calls with 3s sleep), or `"batch"` (single listwise LLM call) and returns top `limit`. |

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
| `rrf-search` | `query [--k N] [--limit N] [--enhance {spell,rewrite,expand}] [--rerank-method {batch,individual,cross_encoder}]` | `enhance_query()` (optional) + `HybridSearch.rrf_search()` + `rerank_results()` (optional) | OpenRouter LLM (`openrouter/free`) + `InvertedIndex.bm25_search()` + `ChunkedSemanticSearch.search_chunks()` + `rrf_score()` + `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")` + `_parse_ranked_ids()` |

## 5. Corrections & Fix Log

Chronological log of additions, refactors, and bug fixes with before/after snippets and under-the-hood explanations.

### Chronological Reference Table (Bugs, Additions & Lessons Learned)

| # | Date / Time | Type | Title & Area | Key Lesson Learned |
|---|---|---|---|---|
| 1 | [2026-12-14](#2026-12-14-semantic--chunked-search-core-review--bug-fixes-clisemantic_searchpy) | Bug Fix | Semantic & Chunked Search Core Fixes (`cli/semantic_search.py`) | Look up 1-based IDs via `document_map[id]` (never 0-based `documents[id]`), unify caches under `CACHE_DIR`, auto-rebuild stale caches, and guard `semantic_chunk()` bounds against empty/short inputs and infinite loops. |
| 2 | [2026-12-19 18:51](#2026-12-19-1851-0100-relative-import-fix-in-clihybrid_searchpy) | Bug Fix | Relative Import Fix (`cli/hybrid_search.py`) | When running scripts directly from `cli/`, use `from lib.<module> import ...` for `cli/lib/` and `from <module> import ...` for siblings—relative imports (`from .foo`) fail without a parent package. |
| 3 | [2026-12-19 19:54](#2026-12-19-1954-0100-return-type-hint--docstring-fix-in-chunkedsemanticsearchsearch_chunks-clisemantic_searchpy) | Bug Fix | Return Type Hint & Docstring Fix in `search_chunks()` (`cli/semantic_search.py`) | Keep type hints (`list[dict[str, Any]]`) and docstrings truthful to the runtime contract so callers fusing heterogeneous engines (BM25 tuples vs. semantic dicts) avoid unpacking bugs. |
| 4 | [2026-12-19 21:26](#2026-12-19-2126-0100-sorting-hybrid-results-descending-sorted-vs-sort-clihybrid_searchpy) | Addition | Sorting Hybrid Results Descending: `sorted()` vs. `.sort()` (`cli/hybrid_search.py`) | Use `sorted()` for non-list iterables like `dict.values()` or non-mutating sorts; `.sort()` mutates a `list` in place and returns `None`. |
| 5 | [2026-12-20 15:38](#2026-12-20-1538-0100-argparse-optional-flags--nargs-clihybrid_search_clipy) | Bug Fix | `argparse` Optional Flags & `nargs="?"` (`cli/hybrid_search_cli.py`) | Omit `nargs` on value flags (`--alpha`, `--limit`) so `default` applies when omitted and bare flags fail cleanly; reserve `nargs="?"` for optional positional args or flags paired with `const`. |
| 6 | [2026-12-20 15:40](#2026-12-20-1540-0100-weighted_search-type-consistency--hygiene-fixes-clihybrid_searchpy--clihybrid_search_clipy) | Bug Fix | `weighted_search` Type, Consistency & Hygiene Fixes (`cli/hybrid_search.py`, `cli/hybrid_search_cli.py`) | Cast NumPy scalars (`float(...)`) at engine boundaries and normalize merged BM25/semantic records into one uniform dict schema before returning. |
| 7 | [2026-12-20 15:45](#2026-12-20-1545-0100-removed-redundant-100-truncation-in-clihybrid_search_clipy) | Refactor | Removed Redundant `[:100]` Truncation in CLI (`cli/hybrid_search_cli.py`) | Truncate display previews in one layer only, never twice. |
| 8 | [2026-12-21 09:08](#2026-12-21-0908-0100-rrf-hybrid-search-bug-fixes--schema-consistency-clihybrid_searchpy--clihybrid_search_clipy) | Bug Fix | RRF Hybrid Search Bug Fixes & Schema Consistency (`cli/hybrid_search.py`, `cli/hybrid_search_cli.py`) | Stop iterating BM25 matches at `bm25_score <= 0` so non-matches don't hijack RRF ranks, and use `None` (never `0` or `0.0`) as the missing-rank sentinel. |
| 9 | [2026-12-25](#llm-integration-summary) | Addition | LLM Query Enhancement (`enhance_query`: `spell`, `rewrite`, `expand`) & `cli/test_llm.py` (`cli/hybrid_search.py`, `cli/hybrid_search_cli.py`) | OpenRouter works seamlessly through the standard `openai` SDK via `base_url="https://openrouter.ai/api/v1"`; isolate a minimal smoke test (`test_llm.py`) to verify API keys and token usage before wiring into search. |
| 10 | [2026-12-25 08:51](#2026-12-25-0851-0100-removed-100-description-truncation-in-search-layer-clisemantic_searchpy--clihybrid_searchpy) | Refactor | Removed `[:100]` Description Truncation in Search Layer (`cli/semantic_search.py`, `cli/hybrid_search.py`) | Retrieval methods must return full document text so downstream rerankers and RAG prompts have complete context; keep preview slicing (`[:100]`) strictly in the CLI presentation layer. |
| 11 | [2026-12-26](#6-status--next-improvements) | Addition | LLM Reranking (`rerank_results`: `individual` pointwise & `batch` listwise) + `5x` Over-Fetching (`cli/hybrid_search.py`, `cli/hybrid_search_cli.py`) | Over-fetch `limit * 5` candidates before reranking so the reranker has room to promote missed gems; batch (listwise) reranking cuts `N` LLM calls to 1 and lets the LLM compare candidates side-by-side. |
| 12 | [2026-12-26 14:49](#2026-12-26-1449-0100-llm-batch-reranking-bug-1-fixed-keyerror-rerank_score-in-rrf-search-cli-output-clihybrid_search_clipy) | Bug Fix | LLM Batch Reranking Bug #1: `KeyError: 'rerank_score'` in `rrf-search` CLI (`cli/hybrid_search_cli.py`) | Branch CLI display explicitly by rerank method (`rerank_score` for `individual` vs. `rerank_rank` for `batch`) instead of assuming every reranker outputs the same key and `/10` scale. |
| 13 | [2026-12-26 15:46](#2026-12-26-1546-0100-llm-batch-reranking-bug-2-fixed-rank-gaps-duplicate-ranks-and-rank-inversion-on-hallucinated-or-duplicate-ids-clihybrid_searchpy) | Bug Fix | LLM Batch Reranking Bug #2: Rank Gaps, Duplicate Ranks & Rank Inversion (`cli/hybrid_search.py`) | Assign `rerank_rank` from the accepted output length (`len(reranked_results) + 1`) in both loops—never from raw LLM output indices—to prevent gaps, duplicates, and fallback rank inversions. |
| 14 | [2026-12-26 16:34](#2026-12-26-1634-0100-llm-batch-reranking-bug-3-fixed-greedy-regex--unguarded-json--int-parsing-clihybrid_searchpy) | Bug Fix | LLM Batch Reranking Bug #3: Greedy Regex, Trailing-Comma JSON & `bool`/`int` Parsing via `_parse_ranked_ids()` (`cli/hybrid_search.py`) | Isolate flat `[...]` chunks with `r"\[[^\[\]]*\]"` (where `^` inside `[...]` means NOT), check `[raw_response] + list(reversed(hits))`, strip trailing commas (`re.sub(r",\s*\]", "]", ...)`), guard `json.loads()`/`int()`, and skip `bool` (`isinstance(item, bool)`) since `bool` subclasses `int` (`int(True) == 1`). |
| 15 | [2026-12-26 17:05](#2026-12-26-1705-0100-llm-reranking-bug-4-fixed-unguarded-nonestrip-in-individual-mode--risky-auto-imports-clihybrid_searchpy) | Bug Fix | LLM Reranking Bug #4: Unguarded `None.strip()` in `individual` Mode & Risky Auto-Imports (`cli/hybrid_search.py`) | Always guard SDK content with `(message.content or "").strip()` since `content` is `str \| None`, and prune accidental IDE auto-imports (`http.client`, `pydoc.doc`, `openai.api_key/responses`) so unused globals can't mask `NameError`s or break across SDK versions. |
| 16 | [2026-12-26 19:21](#2026-12-26-1921-0100-cross-encoder-reranking-explained-bi-encoder-vs-cross-encoder-vs-llm-rerankers) | Concept & Addition | Cross-Encoder Reranking Conceptualization & Implementation (`cross-encoder/ms-marco-TinyBERT-L2-v2`) | Bi-encoders (`all-MiniLM-L6-v2`) pre-compute vectors independently for fast Stage 1 retrieval; Cross-Encoders (`ms-marco-TinyBERT-L2-v2`) score `(query, doc)` pairs together with full cross-attention for accurate, fast (<1s), offline Stage 2 reranking, outputting unbounded float logits (not `/10` scores) and bounded by Stage 1's recall ceiling (`limit * 5` over-fetch). |
| 17 | [2026-12-29 03:51](#2026-12-29-0351-0100-cross-encoder-score-pairing--type-conversion-optimization-clihybrid_searchpy) | Bug Fix & Optimization | Cross-Encoder Score Pairing (`zip`) & Float Conversion (`cli/hybrid_search.py`) | Replace `results.index(result)` + raw `np.float32` assignment with `for result, score in zip(results, scores): result['cross_encoder_score'] = float(score)` to eliminate `O(N²)` deep dict-equality scans, avoid duplicate-dict collision risk, and emit JSON-serializable native Python floats. |

---

### [2026-12-14] Semantic & Chunked Search Core Review & Bug Fixes (`cli/semantic_search.py`)

#### Why These Changes Were Made
In a RAG retrieval engine, errors in the retrieval layer are especially dangerous because **most of them fail silently**:
- Returning the wrong document (`documents[id]` instead of `document_map[id]`) still prints plausible-looking movie titles and similarity scores—you might never notice until reading the description carefully, and an LLM downstream would hallucinate or answer from the wrong movie.
- Loading stale embeddings or splitting caches across directories (`cache/` vs. `cli/cache/`) wastes compute, hides corpus updates, and breaks commands depending on which folder you run them from.
- Dropping short descriptions or hanging on invalid chunking parameters makes the pipeline fragile as soon as you test new inputs or swap in another dataset.

These changes made the semantic and chunked retrieval engines **accurate, deterministic, portable across working directories, and safe to compose into hybrid search** (where BM25 and semantic search must agree on the exact same document IDs and cache directory).

#### System-Wide Impact: Initial State vs. Current State

| System Dimension | Initial State | Current State | Impact on the Whole System |
|---|---|---|---|
| **Chunked search accuracy** | `search_chunks` indexed 0-based `self.documents` with 1-based movie IDs → every result returned the *wrong* movie (`id + 1`), and `id == 5000` threw `IndexError`. | Looks up movies via `self.document_map[movie_idx]` (populated in both `build_chunk_embeddings` and `load_or_create_chunk_embeddings`). | Chunked search returns the **actual movie** that matched the query, with zero off-by-one crashes, and aligns 1-to-1 with BM25 IDs in hybrid search. |
| **Cache architecture & portability** | Keyword search wrote to repo-root `CACHE_DIR`; semantic search wrote to relative `"cache/..."`; `build_chunk_embeddings` didn't create `cache/` at all (`FileNotFoundError` when run from `cli/`). | All three engines (keyword, document semantic, chunked semantic) read/write under `CACHE_DIR` (`<repo_root>/cache/`) and auto-create it via `os.makedirs(..., exist_ok=True)`. | Every CLI command works from any directory, no orphaned `cli/cache/` folders are created, and all cached artifacts live in one predictable place. |
| **Cache freshness & API consistency** | `load_or_create_embeddings` silently kept stale vectors if the corpus size changed, and returned `None` on a cache miss instead of the newly built array. | Rebuilds automatically on both missing and stale caches, and consistently returns the NumPy embeddings array on every code path. | Updating `data/movies.json` no longer produces silent index-to-document mismatches, and callers can rely on the return value without checking `self.embeddings` manually. |
| **Chunking robustness** | `semantic_chunk` returned `[]` for 1-sentence texts when `overlap=1`, returned `[""]` on empty text, and entered an infinite loop if `overlap >= max_chunk_size`. | Validates parameters (`ValueError` on invalid bounds), returns `[]` on empty text, and preserves short/1-sentence inputs as a single chunk. | Safe for arbitrary CLI inputs and future datasets with short blurbs or empty fields—no silent document loss and no hung processes. |
| **Maintainability & onboarding** | `cli/semantic_search.py` had no docstrings or complete type hints, and `README.md` was out of sync with newer CLI commands (`embed-chunks`, `embed_query`). | Full Google-style docstrings + type annotations in `cli/semantic_search.py`, plus unified documentation and synced `README.md`. | Returning to the project after weeks away takes minutes instead of re-reading every line to remember schemas, invariants, and cache contracts. |

**Downstream impact on Hybrid Search & RAG:**
1. **Consistent document identity:** Both `InvertedIndex.docmap` and `SemanticSearch.document_map` reliably key movies by `document["id"]`, so merging ranked lists by movie ID aligns scores accurately across engines.
2. **Single shared cache root (`CACHE_DIR`):** `HybridSearch` loads (or builds) both `index.pkl` and `chunk_embeddings.npy` in the same process directly from `<repo_root>/cache/` without path workarounds.

#### Fix 1 — Stale Cache & Missing Return in `load_or_create_embeddings`

**What went wrong (Before):**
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
1. **Stale cache:** If the cache existed *and* `len(self.embeddings) != len(documents)`, Python skipped the `else:` block, never rebuilt the embeddings, and returned `None` while keeping stale vectors in `self.embeddings`.
2. **Missing `return`:** On a cache miss, `self.build_embeddings(documents)` ran, but its return value wasn't returned—so callers received `None` instead of the NumPy array.

**How it was fixed (After):**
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
Only a valid cache hit returns early; both stale-cache and missing-cache paths fall through to `return self.build_embeddings(documents)`.

#### Fix 2 — Off-by-One Movie Lookup (`IndexError` on ID 5000) in `search_chunks`

**What went wrong (Before):**
`build_chunk_embeddings` recorded each movie's **1-based ID** (`"movie_idx": document["id"]`, values `1..5000`), but `search_chunks` indexed the **0-based list** `self.documents`:
```python
# Before
movie = self.documents[movie_idx]  # list indices are 0..4999!
```
Every result returned the wrong movie (`id + 1`), and movie `id=5000` crashed with `IndexError: list index out of range`.

**How it was fixed (After):**
```python
# After (in search_chunks)
movie = self.document_map[movie_idx]
```
And `build_chunk_embeddings` now populates `self.document_map[document["id"]] = document` inside its loop so `document_map` is ready even when `build_chunk_embeddings` is called directly.

**Key distinction:** `self.documents[i]` is a 0-based positional list (`0..N-1`), whereas `self.document_map[doc_id]` is a dict keyed by `document["id"]` (`1..N` or arbitrary IDs).

#### Fix 3 — Relative Cache Paths & Missing Directory Creation

**What went wrong (Before):**
`InvertedIndex` wrote to `CACHE_DIR` (`<repo_root>/cache`), whereas `SemanticSearch` and `ChunkedSemanticSearch` used relative `"cache/..."` strings and `build_chunk_embeddings` never created the directory—causing `FileNotFoundError` when run from inside `cli/` and splitting caches across `<repo_root>/cache/` and `cli/cache/`.

**How it was fixed (After):**
Imported `CACHE_DIR` from `lib.search_utils`, replaced all hardcoded `"cache/..."` paths with `os.path.join(CACHE_DIR, ...)`, and added `os.makedirs(CACHE_DIR, exist_ok=True)` in both `build_embeddings` and `build_chunk_embeddings`.

#### Fix 4 — Sliding-Window Edge Cases in `semantic_chunk`

**What went wrong (Before):**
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
1. **1-sentence input with `overlap=1`:** `0 + 1 < 1` was `False`, returning `[]` and dropping the text.
2. **`overlap >= max_chunk_size`:** `step <= 0`, causing an infinite loop.
3. **Empty/whitespace input:** `re.split(...)` on `""` returned `[""]` instead of `[]`.

**How it was fixed (After):**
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
**Trace example (`max_chunk_size=4, overlap=1`, `step=3`):**
- 0 sentences (`""`) → `[]`
- 1 sentence (`["S1."]`) → `["S1."]`
- 4 sentences (`S1..S4`) → `["S1. S2. S3. S4."]`
- 5 sentences (`S1..S5`) → `["S1. S2. S3. S4.", "S4. S5."]`
- 7 sentences (`S1..S7`) → `["S1. S2. S3. S4.", "S4. S5. S6. S7."]` (stops via `end >= len(splitted_text)` without emitting a redundant overlap-only chunk)

#### Verification Performed
- `semantic_chunk`: verified empty/whitespace text, 1-sentence text with `overlap=1`, exact boundary sizes (4, 5, 7 sentences), `overlap=0`, and `ValueError` on invalid `(max_chunk_size, overlap)` pairs (`(0, 0)`, `(-1, 0)`, `(2, 2)`, `(2, 3)`, `(2, -1)`).
- `ChunkedSemanticSearch.search_chunks`: verified 1-based ID lookup including `id == 5000` on a 2-document corpus (correct movie title, no `IndexError`).
- `CACHE_DIR`: verified path resolution pointing to `<repo_root>/cache`.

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

---

### [2026-12-25 08:51 +01:00] Removed `[:100]` Description Truncation in Search Layer (`cli/semantic_search.py` & `cli/hybrid_search.py`)

#### What changed (Before)
```python
# Before (cli/semantic_search.py — ChunkedSemanticSearch.search_chunks)
results.append({
    "id": movie_idx,
    "title": movie["title"],
    "document": movie["description"][:100],
    "score": round(score, 3),
})
```
```python
# Before (cli/hybrid_search.py — HybridSearch.rrf_search)
combined[doc_id] = {
    "id": doc_id,
    "title": doc["title"],
    "document": doc["description"][:100],
    "bm25_rank": rank,
    "semantic_rank": None,
    "rrf_score": rrf_score(rank, k),
}
```

#### Why this was done (Under the Hood)
1. **Downstream reranking & RAG need full context:** Cutting `"document"` to 100 characters inside the retrieval layer threw away most of each movie's plot summary before downstream stages ever saw it. An LLM reranker, cross-encoder reranker, or RAG answer-generation prompt receiving `results` from `rrf_search()` / `search_chunks()` needs the **full description** to accurately judge relevance and ground its answers.
2. **Separation of concerns (data layer vs. presentation layer):** Truncating text for terminal readability is a **CLI display concern**, not a retrieval-engine concern. Keeping full text in the search layer makes `search_chunks()` and `rrf_search()` reusable for both CLI display and downstream ML/LLM pipelines.

#### How it was updated (After)
```python
# After (cli/semantic_search.py — ChunkedSemanticSearch.search_chunks)
results.append({
    "id": movie_idx,
    "title": movie["title"],
    "document": movie["description"],
    "score": round(score, 3),
})
```
```python
# After (cli/hybrid_search.py — HybridSearch.rrf_search)
combined[doc_id] = {
    "id": doc_id,
    "title": doc["title"],
    "document": doc["description"],
    "bm25_rank": rank,
    "semantic_rank": None,
    "rrf_score": rrf_score(rank, k),
}
```

#### Key Takeaway & Follow-up Notes
- Search methods should return **complete document text** so rerankers and LLM prompts have full context; any preview slicing (`[:100]`) belongs strictly in CLI print formatting (`cli/semantic_search_cli.py`, `cli/hybrid_search_cli.py`).
- **Intentional scope note:** `HybridSearch.weighted_search()` (`cli/hybrid_search.py`) intentionally keeps `result[1]["description"][:100]` on its BM25-only branch since LLM reranking is wired exclusively to `rrf_search()`. Any CLI preview truncation for `rrf-search` or `search-chunked` can be applied at print time in the CLI layer.

---

### [2026-12-26 14:49 +01:00] LLM Batch Reranking Bug #1 (Fixed): `KeyError: 'rerank_score'` in `rrf-search` CLI Output (`cli/hybrid_search_cli.py`)

#### What went wrong (Before)
```python
# Before (cli/hybrid_search.py — rerank_results)
# individual branch attaches:
result["rerank_score"] = float(match.group() if match else 0.0)
# batch branch attaches:
doc["rerank_rank"] = rank
```
```python
# Before (cli/hybrid_search_cli.py — rrf-search print loop)
for i, res in enumerate(results, start=1):
    print(f"{i}.  {res['title']}")
    if args.rerank_method:
        print(f"  Reranked Score: {res['rerank_score']:.3f}/10")
    print(f"   RRF Score: {res['rrf_score']:.3f}")
    print(f"   BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
    print(f"   {res['document'][:100]}...\n")
```

#### Why this happens (Under the Hood)
1. **Contract mismatch between pointwise and listwise rerankers:** `individual` (pointwise) assigns a cardinal score (`0.0–10.0`) stored under `"rerank_score"`, whereas `batch` (listwise) assigns an ordinal position (`1, 2, 3...`) stored under `"rerank_rank"`.
2. **Unconditional key access on truthy `--rerank-method`:** Checking `if args.rerank_method:` treats every reranking method identically and immediately indexes `res['rerank_score']`. Running `--rerank-method batch` completes the LLM call (spending tokens/quota) and then crashes on the first printed item with `KeyError: 'rerank_score'`.
3. **Extensibility concern:** Future rerankers (e.g., cross-encoders outputting unbounded logits rather than `/10` scores) also have their own metric semantics and display formats.

#### How it was fixed (After)
```python
# After (cli/hybrid_search_cli.py — rrf-search print loop)
for i, res in enumerate(results, start=1):
    print(f"{i}.  {res['title']}")
    if args.rerank_method == "individual":
        print(f"   Rerank Score: {res['rerank_score']:.3f}/10")
    elif args.rerank_method == "batch":
        print(f"   Rerank Rank: {res['rerank_rank']}")
    print(f"   RRF Score: {res['rrf_score']:.3f}")
    print(f"   BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
    print(f"   {res['document'][:100]}...\n")
```

#### Key Takeaway
- Always match CLI presentation formatting to the specific reranker's output contract (`rerank_score` vs. `rerank_rank` vs. cross-encoder logit) rather than assuming a single shared key and `/10` scale.

---

### [2026-12-26 15:46 +01:00] LLM Batch Reranking Bug #2 (Fixed): Rank Gaps, Duplicate Ranks, and Rank Inversion on Hallucinated or Duplicate IDs (`cli/hybrid_search.py`)

#### What went wrong (Before)
```python
# Before (cli/hybrid_search.py — rerank_results, batch branch)
reranked_results = []
seen = set()
for rank, raw_id in enumerate(ranked_ids, start=1):
    doc_id = int(raw_id)
    if doc_id in doc_map and doc_id not in seen:
        seen.add(doc_id)
        doc = doc_map[doc_id]
        doc["rerank_rank"] = rank
        reranked_results.append(doc)

for doc in results:
    if doc["id"] not in seen:
        doc["rerank_rank"] = len(reranked_results) + 1
        reranked_results.append(doc)
return reranked_results[:limit]
```

#### Why this happens (Under the Hood)
1. **Two inconsistent rank counters across the two loops:** Loop 1 derives `rerank_rank` from the raw LLM output index (`enumerate(ranked_ids, start=1)`), which increments even when an ID is skipped (hallucinated or duplicated). Loop 2 (fallback for omitted docs) derives `rerank_rank` from the accepted output count (`len(reranked_results) + 1`).
2. **Three compounding failure modes when the LLM emits an invalid or repeated ID** (e.g., `doc_map = {10, 20, 30}` and LLM returns `[75, 20, 20, 10]`):
   - **Rank gaps:** `doc_20` receives `rerank_rank = 2` (no document receives rank `1`).
   - **Duplicate ranks:** With `[75, 20, 10]`, both `doc_10` (from `rank=3`) and fallback `doc_30` (from `len(reranked_results) + 1 = 3`) receive `rerank_rank = 3`.
   - **Rank inversion:** With `[75, 20, 20, 10]`, `doc_10` gets `rerank_rank = 4` while omitted fallback `doc_30` gets `rerank_rank = 3` — giving an unranked fallback movie a better rank number than a movie explicitly ranked by the LLM.

#### How it was fixed (After)
```python
# After (cli/hybrid_search.py — rerank_results, batch branch)
reranked_results = []
seen = set()
for raw_id in ranked_ids:
    doc_id = int(raw_id)
    if doc_id in doc_map and doc_id not in seen:
        seen.add(doc_id)
        doc = doc_map[doc_id]
        doc["rerank_rank"] = len(reranked_results) + 1
        reranked_results.append(doc)

for doc in results:
    if doc["id"] not in seen:
        doc["rerank_rank"] = len(reranked_results) + 1
        reranked_results.append(doc)

return reranked_results[:limit]
```

#### Key Takeaway
- Always assign sequential ranks from the accepted output list (`len(reranked_results) + 1`) rather than the raw index of untrusted LLM output, preserving the invariant `reranked_results[i]["rerank_rank"] == i + 1` with no gaps, duplicates, or inversions.

---

### [2026-12-26 16:34 +01:00] LLM Batch Reranking Bug #3 (Fixed): Greedy Regex & Unguarded JSON / `int()` Parsing (`cli/hybrid_search.py`)

#### What went wrong (Before)
```python
# Before (cli/hybrid_search.py — rerank_results, batch branch)
raw_response = (responses.choices[0].message.content or "").strip()

# Extract JSON array from the response
match = re.search(r"\[.*\]", raw_response, re.DOTALL)
ranked_ids = json.loads(match.group()) if match else []

reranked_results = []
seen = set()
for rank, raw_id in enumerate(ranked_ids, start=1):
    doc_id = int(raw_id)
```

#### Why this happens (Under the Hood)
1. **Greedy `r"\[.*\]"` spans across multiple bracket pairs (`json.JSONDecodeError`):** `.*` matches from the very first `[` to the very last `]`. If an LLM includes brackets in a preamble (`For [family bear movie]: [12, 45, 3]`), inside `<think>Compare [12] vs [45]...</think>\n[45, 12, 3]`, or in a trailing note (`[12, 45, 3]\n[Note: ordered by relevance]`), `match.group()` spans across both bracket pairs and crashes `json.loads()`. Even non-greedy `r"\[.*?\]"` fails here by matching `[12]` inside `<think>` or `[family bear movie]` first.
2. **Malformed JSON inside brackets (`json.JSONDecodeError`):** Trailing commas (`[12, 45, 3,]`), single quotes, or unquoted text inside `[...]` trigger an unhandled `JSONDecodeError` instead of falling back to the RRF order.
3. **Valid JSON with wrong element types (`TypeError` / `ValueError` + `bool` trap):** Valid JSON arrays like `[{"id": 12}]`, `["Paddington"]`, or `[[12, 45]]` crash `int(raw_id)`. Additionally, Python `bool` is a subclass of `int` (`int(True) == 1`), so `[true]` could silently match movie ID `1`.

#### How it was fixed (After)
```python
# After (cli/hybrid_search.py — helper used by rerank_results, batch branch)
def _parse_ranked_ids(raw_response: str) -> list[int]:
    regex_hits = re.findall(r"\[[^\[\]]*\]", raw_response)
    candidates = [raw_response] + list(reversed(regex_hits))
    for candidate in candidates:
        cleaned = re.sub(r",\s*\]", "]", candidate)
        try:
            parsed = json.loads(cleaned)
        except json.JSONDecodeError:
            continue
        if isinstance(parsed, list):
            ids: list[int] = []
            for item in parsed:
                if isinstance(item, bool):
                    continue
                try:
                    ids.append(int(item))
                except (ValueError, TypeError):
                    continue
            if ids:
                return ids
    return []
```

#### Deep-Dive Notes (Q&A)

##### 1. How the regex pattern `r"\[[^\[\]]*\]"` works (and why `^` does NOT mean "starts with" here)
In regex, `^` has **two different meanings** depending on where it sits:
- **Outside `[...]`:** `^` is a start-of-string/line anchor (`^cat` matches `"catnip"`, not `"my cat"`).
- **As the very first character INSIDE `[...]`:** `^` **negates** the character class, meaning **"NOT any of these characters"** (e.g., `[^0-9]` = any non-digit; `[^a]` = any character except `a`).

Because `[` and `]` define character classes in regex, matching a **literal** bracket requires escaping with a backslash (`\[` and `\]`). Breaking `r"\[[^\[\]]*\]"` into 3 parts:
```text
\[          [^\[\]]*          \]
▲              ▲               ▲
│              │               └─ Part 3: literal closing "]"
│              └─ Part 2: zero or more characters that are NOT "[" and NOT "]"
└─ Part 1: literal opening "["
```
In plain English: **"Find a `[`, followed by any characters EXCEPT another `[` or `]`, followed by a `]`."**

- **Why this beats `r"\[.*\]"`:** On `For [family bear movie], top picks are: [12, 45, 3]`, `.*` swallows everything from the first `[` to the last `]`, producing one broken string. `[^\[\]]*` refuses to cross another bracket, cleanly isolating two separate matches: `['[family bear movie]', '[12, 45, 3]']`.
- **Why this also beats non-greedy `r"\[.*?\]"`:** On an unclosed bracket like `Here is [my ranking: [12, 45, 3]`, `.*?` starts at `[my` and swallows `[12` up to the first `]`, producing broken text. `[^\[\]]*` rejects the second `[`, abandons `[my`, restarts at `[12`, and cleanly extracts `"[12, 45, 3]"`.

##### 2. How `candidates = [raw_response] + list(reversed(regex_hits))` works (and why the full `raw_response` is at index 0)
This expression concatenates **two separate lists** with `+`:
1. **`[raw_response]`** — a 1-element list containing the full raw string, placed **outside** of `reversed(...)` and prepended to the front.
2. **`list(reversed(regex_hits))`** — only the regex matches are reversed (flipped from left-to-right to right-to-left; `list(...)` materializes the `reversed()` iterator so `+` can join it).

Example with `raw_response = "[12, 45, 3]\n[Note: ordered by relevance]"`:
- `regex_hits` = `['[12, 45, 3]', '[Note: ordered by relevance]']`
- `list(reversed(regex_hits))` = `['[Note: ordered by relevance]', '[12, 45, 3]']`
- `candidates` =
  - `index 0`: `'[12, 45, 3]\n[Note: ordered by relevance]'` *(full `raw_response`)* → fails `json.loads` → `continue`
  - `index 1`: `'[Note: ordered by relevance]'` *(last regex hit)* → fails `json.loads` → `continue`
  - `index 2`: `'[12, 45, 3]'` *(earlier regex hit)* → succeeds → returns `[12, 45, 3]`

**Why this order:**
- **Index 0 (`raw_response`) first:** On the happy path where the LLM returns pure JSON (`"[12, 45, 3]"`), `json.loads` succeeds immediately while reusing a single parsing loop.
- **Reversed regex hits next:** LLMs most frequently add commentary or `<think>` blocks *before* the final answer (`<think>Compare [12] vs [45]</think>\n[45, 12, 3]`), so checking from the end picks the final list `[45, 12, 3]` instead of an earlier `[12]` citation. Trailing non-JSON notes like `[Note: ...]` safely fail `json.loads` and fall through to the real list.

##### 3. Why strict JSON rejects trailing commas (and how we handle them)
- In **Python** (and modern JS/TS), `[12, 45, 3,]` is valid syntax, so LLMs trained heavily on code frequently emit trailing commas—especially in multi-line arrays (`[\n 12,\n 45,\n 3,\n]`).
- In **strict JSON (RFC 8259)**, trailing commas are forbidden, causing `json.loads("[12, 45, 3,]")` to raise `JSONDecodeError`.
- Running `cleaned = re.sub(r",\s*\]", "]", candidate)` before `json.loads(cleaned)` strips any comma followed by optional whitespace (`\s*`) and a literal `]` (`\]`), cleanly salvaging both single-line and multi-line trailing-comma arrays without losing strict JSON compatibility (unlike `ast.literal_eval`, which breaks on lowercase JSON literals like `true`/`false`/`null`).

##### 4. What `json.loads()` and `if isinstance(item, bool): continue` do
- **`json.loads()` ("load string"):** Deserializes a JSON-formatted `str` returned by the LLM (e.g. `"[12, 45, 3]"`) into real Python objects (`[12, 45, 3]` as a `list[int]`). Without it, iterating over the string yields individual characters (`'['`, `'1'`, `'2'`, `','`, ...) rather than document IDs. Invalid JSON raises `json.JSONDecodeError`, which our `try/except` catches cleanly.
- **`if isinstance(item, bool): continue`:** Skips boolean values (`True`/`False`) before calling `int(item)`. In Python, `bool` is a subclass of `int` (`isinstance(True, int)` is `True`), so `int(True)` does **not** raise an error—it silently returns `1` (`int(False)` returns `0`), which could accidentally promote movie ID `1` to rank #1 if the LLM emits `[true, ...]`.
- **One-way inheritance direction:** `bool` inherits from `int`, **not** the other way around. `isinstance(3, bool)`, `isinstance(1, bool)`, and `isinstance(0, bool)` are all **`False`**, so every real integer passes right through to `int(item)` untouched.

#### Key Takeaway
- Never trust free-tier LLM outputs to obey raw-JSON formatting instructions: isolate flat `[...]` blocks with `r"\[[^\[\]]*\]"`, check candidates defensively with `try/except`, filter out `bool` and non-integer elements, and fall back to `[]` so the existing RRF fallback loop keeps the search working cleanly.

---

### [2026-12-26 17:05 +01:00] LLM Reranking Bug #4 (Fixed): Unguarded `None.strip()` in `individual` Mode & Risky Auto-Imports (`cli/hybrid_search.py`)

#### What was wrong (Before)
```python
# Before (cli/hybrid_search.py — top-level imports)
from http import client
import os
from pydoc import doc
from pyexpat.errors import messages
import time
import re
import json
from dotenv import load_dotenv
from openai import OpenAI, api_key, responses
from openai.types.chat import ChatCompletionMessageParam
```
```python
# Before (cli/hybrid_search.py — rerank_results, individual branch)
raw_score = responses.choices[0].message.content.strip()
```

#### Why this happened (Under the Hood)
1. **`AttributeError` on `None` LLM content:** `message.content` in the OpenAI SDK has type `str | None` (e.g., safety refusals, empty completions, or exhausted reasoning tokens on `openrouter/free`). Calling `.strip()` directly on `None` crashes an entire multi-minute `individual` rerank loop instead of defaulting that movie's score to `0.0`.
2. **Stray IDE auto-imports masking bugs & risking `ImportError`:** Unused imports (`http.client`, `pydoc.doc`, `pyexpat.errors.messages`, `openai.api_key`, `openai.responses`) matched local variable names. Shadowing those names in module scope masks `NameError` typos with confusing type errors, and importing `api_key`/`responses` from top-level `openai` is fragile across SDK versions.

#### How it was fixed (After)
```python
# After (cli/hybrid_search.py — top-level imports)
import json
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam
```
```python
# After (cli/hybrid_search.py — rerank_results, individual branch)
raw_score = (responses.choices[0].message.content or "").strip()
```

#### Key Takeaway
- Always guard `responses.choices[0].message.content` with `(content or "").strip()` before string operations, and periodically prune accidental IDE auto-imports so unused globals cannot shadow local variables or break across library versions.

---

### [2026-12-26 19:21 +01:00] Cross-Encoder Reranking Explained: Bi-Encoder vs. Cross-Encoder vs. LLM Rerankers

#### Mental Model: Resume Screening vs. Face-to-Face Interview
Imagine hiring for one role (**user query**) from **5,000 applicants** (**movies**):

1. **Stage 1 — Bi-Encoder (`all-MiniLM-L6-v2`, used in `ChunkedSemanticSearch`) = Blind Resume Screening**
   - Each movie chunk is encoded into a fixed 384-dimensional vector **in advance**, never knowing what the query will be (`cache/chunk_embeddings.npy`).
   - The query is encoded into its own 384-dimensional vector **separately**, never seeing the movies.
   - Relevance is estimated by cosine similarity between the two independent vectors.
   - **Strength:** Blazingly fast (milliseconds over thousands of documents because document vectors are pre-computed).
   - **Limitation (The Information Bottleneck):** Compressing an entire multi-sentence passage into one fixed vector forces the model to guess what might be asked later; query tokens and document tokens never compare word-to-word directly, so subtle phrasing, negation, or multi-hop intent can be lost.

2. **Stage 2 — Cross-Encoder (`cross-encoder/ms-marco-TinyBERT-L2-v2`, used in `rerank_results`) = Face-to-Face Interview with the Top 25 Finalists**
   - Both texts are concatenated and fed into the transformer **together as one single input**:
     ```text
     [CLS]  "family movie about bears"  [SEP]  "Paddington - A young Peruvian bear travels to London..."  [SEP]
     ```
   - Inside every transformer self-attention layer, **every token in the query attends directly to every token in the movie title and description** (full cross-attention). For example, `"family"` can attend directly to `"young"`, `"children"`, or `"warm-hearted"`, while `"bears"` attends to `"Peruvian bear"` — and `"not scary"` can directly penalize horror descriptions.
   - Instead of producing a 384-dim embedding, a linear classification head on `[CLS]` outputs **one single unbounded float relevance score (logit)** (e.g., `+6.42` for a strong match, `-5.18` for an irrelevant match; higher = more relevant).
   - **Strength:** Substantially higher ranking accuracy than a bi-encoder while staying 100% local, offline, deterministic, and sub-second for 25–50 candidates.
   - **Limitation:** Cannot be pre-computed because the score depends on the specific `(query, document)` pair — running it on all 5,000 movies at query time would be far too slow (O(N) full forward passes per query).

#### The Two-Stage Retrieval Funnel & Recall Ceiling
```text
  5,000 movies
       │
       ▼  Stage 1: Fast Retrieval  (BM25 + Bi-Encoder Chunk Search → RRF)
          Pre-computed index & embeddings → milliseconds
  Top 25 finalists  (fetch_limit = args.limit * 5)
       │
       ▼  Stage 2: Cross-Encoder Reranking  (reads all 25 (query, title - doc) pairs together)
          Deep token-to-token cross-attention → < 1 second locally on CPU
  Top 5 final results  (args.limit)
```

- **Why `5×` over-fetching matters:** Stage 2 has a strict **recall ceiling** — it can only reorder candidates handed to it by Stage 1. If the true best movie ranked #14 in Stage 1 RRF and you only fetched `limit = 5`, the cross-encoder would never even see it. Fetching `limit * 5` (e.g., 25 candidates for top 5) gives the cross-encoder room to rescue high-relevance matches without blowing up latency.
- **Why full descriptions matter:** Truncating `"document"` to 100 characters in Stage 1 starves the cross-encoder of plot evidence; keeping full descriptions in `search_chunks()` and `rrf_search()` lets cross-attention inspect the complete summary (up to the model's 512-token BERT context window).

#### Understanding Cross-Encoder Logits & Model Choices

- **Unbounded raw logits (negative scores are normal!):**
  - Cross-encoders trained with binary cross-entropy / ranking loss on MS MARCO output **raw logits** in `(-∞, +∞)`, not cosine similarities in `[-1, 1]` and not `/10` ratings.
  - A score of `-2.15` does not mean a bug — it simply means the model thinks the pair is less relevant than a `+4.80` pair. Only **relative ordering** determines the final ranking.
  - If a bounded `(0, 1)` confidence score is ever wanted for UI display, applying the logistic sigmoid $\sigma(x) = \frac{1}{1 + e^{-x}}$ maps logits monotonically to `(0, 1)` without changing rank order.
- **Why `cross-encoder/ms-marco-TinyBERT-L2-v2` (and drop-in alternatives):**
  - **MS MARCO** (*Microsoft MAchine Reading COmprehension*) is a large-scale passage-ranking dataset built from real Bing search queries and human-annotated relevant passages, making models fine-tuned on it strong general-purpose query→document rerankers.
  - This repo uses **`cross-encoder/ms-marco-TinyBERT-L2-v2`** — a distilled **2-layer** TinyBERT architecture optimized for ultra-fast CPU inference.
  - **Speed vs. accuracy spectrum** (all drop-in replacements via `CrossEncoder("<name>")`):
    - `cross-encoder/ms-marco-TinyBERT-L2-v2` (2 layers) → fastest on CPU, ideal default for interactive CLI queries.
    - `cross-encoder/ms-marco-MiniLM-L-6-v2` (6 layers) → balanced speed and stronger nuance accuracy.
    - `cross-encoder/ms-marco-MiniLM-L-12-v2` (12 layers) → highest accuracy of the MS MARCO MiniLM family, slower on CPU.
- **Token window caveat:** BERT/TinyBERT cross-encoders truncate combined `[CLS] query [SEP] doc [SEP]` inputs at **512 tokens**, which comfortably fits almost all movie descriptions in `movies.json`, though very long documents in other corpora would need chunk-level reranking.

#### Comparison: Bi-Encoder vs. Cross-Encoder vs. LLM Rerankers

| Dimension | Bi-Encoder (`all-MiniLM-L6-v2`) | LLM `individual` (Pointwise) | LLM `batch` (Listwise) | **Cross-Encoder (`ms-marco-TinyBERT-L2-v2`)** |
|---|---|---|---|---|
| **Role in pipeline** | Stage 1 fast retrieval | Stage 2 reranking | Stage 2 reranking | **Stage 2 reranking** |
| **Input encoding** | Query & doc encoded **separately** | 1 `(query, doc)` per prompt | All candidates in 1 prompt | `(query, doc)` pair encoded **together** |
| **Pre-computable?** | Yes (`chunk_embeddings.npy`) | No | No | No |
| **Runs where?** | Locally (`sentence-transformers`) | Remote API (OpenRouter) | Remote API (OpenRouter) | **Locally** (`sentence-transformers`) |
| **Latency (25 docs)** | Milliseconds | ~75s (with `sleep(3)`) | ~2–5s (1 API call) | **< 1 second** |
| **Cost & reliability** | $0, offline, deterministic | Rate limits, `None` risk | Rate limits, JSON parsing risk | **$0, offline, deterministic** |
| **Output format** | Cosine similarity (`-1.0` to `1.0`) | `0–10` float (`rerank_score`) | `1..N` int (`rerank_rank`) | **Unbounded float logit** (`cross_encoder_score`, higher = better) |

#### Usage Pattern (`sentence-transformers`)
```python
from sentence_transformers import CrossEncoder

cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
pairs = [[query, f"{doc.get('title', '')} - {doc.get('document', '')}"] for doc in results]
scores = cross_encoder.predict(pairs)  # one float32 logit per (query, doc) pair

for doc, score in zip(results, scores):
    doc["cross_encoder_score"] = float(score)  # convert np.float32 -> plain Python float

sorted_results = sorted(results, key=lambda x: x["cross_encoder_score"], reverse=True)
```
*(Prefer `zip(results, scores)` + `float(score)` over index lookups for O(N) pairing and plain Python float serialization; for repeated queries in a long-lived process, instantiate `CrossEncoder` once and reuse it rather than reloading weights on every call.)*

#### Key Takeaway
- Pair a **fast Bi-Encoder + BM25 (RRF)** in Stage 1 with a **local Cross-Encoder** in Stage 2 ("retrieve fast, rerank smart"). Always over-fetch Stage 1 (`limit * 5`) so the cross-encoder has high-recall candidates to work with, and format Cross-Encoder outputs as raw unbounded logits (e.g., `Cross Encoder Score: 4.812`), never `/10`.

---

### [2026-12-29 03:51 +01:00] Cross-Encoder Score Pairing & Type Conversion Optimization (`cli/hybrid_search.py`)

#### Pre-Change (Before)
Initial version had an `UnboundLocalError` typo (`for result in result:`), followed by an intermediate `results.index(result)` lookup storing raw NumPy `float32` scalars:
```python
# Before (cli/hybrid_search.py — rerank_results, cross_encoder branch)
# Initial typo:
for result in result:
    result['cross_encoder_score'] = scores[results.index(result)]

# Intermediate fix (functional, but O(N²) + NumPy scalar):
for result in results:
    result['cross_encoder_score'] = scores[results.index(result)]
```

#### Post-Change (After)
```python
# After (cli/hybrid_search.py — rerank_results, cross_encoder branch)
for result, score in zip(results, scores):
    result['cross_encoder_score'] = float(score)
```

#### Why the Change Was Carried Out (Under the Hood)
1. **Correctness (`UnboundLocalError` + `.index()` collision risk):**
   - The original `for result in result:` referenced the loop variable before assignment and immediately raised `UnboundLocalError` at runtime.
   - Even after fixing the variable name to `results`, `results.index(result)` searches from index `0` using **value equality (`==`)** rather than positional alignment. If two candidate dicts ever held identical values, `.index()` would always return the *first* matching index and assign the wrong score to the second item. `zip(results, scores)` guarantees exact 1-to-1 positional pairing directly matching the order in which `pair` was constructed for `cross_encoder.predict(pair)`.
2. **Type hygiene at the ML/Python boundary (`np.float32` → `float`):**
   - `CrossEncoder.predict()` returns a NumPy `ndarray` of `np.float32` values. Storing raw `np.float32` inside result dicts breaks standard `json.dumps(results)` (`TypeError: Object of type float32 is not JSON serializable`) and makes dict schemas inconsistent with `rrf_score` and `rerank_score` (both native Python `float`s). Casting `float(score)` converts each score cleanly at the boundary.
3. **Readability & Pythonic clarity:** `zip(results, scores)` expresses the parallel-sequence invariant explicitly in one line without redundant reverse-lookup machinery.

#### Performance Implications

| Metric | Before (`results.index(result)`) | After (`zip(results, scores)`) | Impact |
|---|---|---|---|
| **Time complexity** | **$O(N^2 \cdot K)$** (where $K$ is dict comparison cost across full title & description strings) | **$O(N)$** (single lock-step pass, zero equality comparisons) | Eliminates quadratic scaling as Stage 2 candidate pools grow |
| **Lookup comparisons (`N = 25`, default `--limit 5`)** | Up to $25 \times 26 / 2 = 325$ dict scans | **$0$** index scans (25 direct iterator steps) | Negligible wall-clock diff at $N=25$, cleaner CPU cache profile |
| **Lookup comparisons (`N = 500`, e.g., `--limit 100`)** | Up to $125,250$ dict scans | **$0$** index scans (500 direct iterator steps) | Avoids unnecessary Python-level overhead scaling quadratically |
| **Extra memory** | None (beyond temporary scan overhead) | **$O(1)$** (lazy `zip` iterator — no intermediate list allocated) | Zero additional memory overhead |
| **Downstream serialization** | Fails `json.dumps()` on `np.float32` | Native Python `float` — immediately JSON- and API-ready | Safe for future API/RAG evaluation logging without extra conversion passes |

*(Note: While `zip()` eliminates Python loop overhead, the dominant runtime cost in the `cross_encoder` branch remains loading `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")` on every call — caching/reusing that model instance across queries is tracked in Section 6.)*

#### Key Takeaway
- Never use `list.index(item)` inside a `for item in list:` loop to align a parallel array — use `zip(results, scores)` (or `enumerate()`) for guaranteed `O(N)` positional pairing, and cast NumPy scalars with `float(score)` at engine boundaries.

## 6. Status & Next Improvements

- **Recently completed:**
  - Implemented `ChunkedSemanticSearch.search_chunks()` and the `search-chunked` CLI command.
  - Fixed 1-based movie lookup (`document_map[movie_idx]`), unified all cache paths on `CACHE_DIR`, fixed stale-cache rebuild in `load_or_create_embeddings`, and hardened `semantic_chunk()` edge cases.
  - Implemented `normalize_scores()`, `hybrid_score()`, `rrf_score()`, `HybridSearch.weighted_search()`, `HybridSearch.rrf_search()`, and the `normalize` / `weighted-search` / `rrf-search` CLI commands in `cli/hybrid_search.py` and `cli/hybrid_search_cli.py`, with clean `argparse` flags, pure Python float scores, zero-score BM25 filtering for RRF, and accurate type hints.
  - Removed `[:100]` description truncation in `ChunkedSemanticSearch.search_chunks()` and `HybridSearch.rrf_search()` so downstream rerankers and RAG prompts receive full movie descriptions.
  - Added LLM query enhancement (`enhance_query()` supporting `spell`, `rewrite`, and `expand`) via OpenRouter (`openrouter/free` with the `openai` SDK and `python-dotenv`), wired into `rrf-search --enhance`, along with the standalone `cli/test_llm.py` smoke test.
  - Implemented Stage 2 reranking (`rerank_results()`) with `5x` candidate over-fetching in `rrf-search --rerank-method`, supporting `individual` (pointwise LLM), `batch` (listwise LLM with defensive `_parse_ranked_ids()` parsing, contiguous `rerank_rank` assignment, and `None`-safe handling), and `cross_encoder` (local `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")` with `O(N)` `zip(results, scores)` pairing and native `float(score)` conversion).
  - Corrected `ChunkedSemanticSearch.search_chunks()` return type hint (`list[dict[str, Any]]`) and docstring to match its actual dict output.
- **Optional next improvements:**
  1. **Cache `CrossEncoder` instance across calls (`cli/hybrid_search.py`):** reuse a single loaded `CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")` instance (e.g., module-level lazy singleton or `HybridSearch` attribute) rather than reloading model weights on every `rerank_results()` invocation.
  2. Vectorize cosine similarity in `search_chunks()` using NumPy matrix multiplication (`(chunk_embeddings @ query_embedding) / norms`) for faster queries over large chunk sets.
  3. Round `search_chunks()` score to 4 decimals (`round(float(score), 4)`) to match `:.4f` CLI display precision and avoid `np.float32` scalars.
  4. Validate `len(chunk_embeddings) == len(chunk_metadata)` when loading cached chunk files.
  5. Unify CLI subcommand naming in `cli/semantic_search_cli.py` (currently `embed-chunks`, `semantic-chunk`, `search-chunked` use hyphens while `embed_text`, `verify_embeddings`, `embed_query` use underscores) and wrap `search-chunked` setup in a helper function in `cli/semantic_search.py`.
  6. Filter zero-score documents inside `InvertedIndex.bm25_search()` itself (so all callers skip non-matches automatically) and forward `args.k1`/`args.b` in `bm25_tf_command()`.
  7. Handle unknown `method` values in `enhance_query()` with a `ValueError`, and append expanded terms to the original query for `--enhance expand` (or adjust the prompt).
  8. Add retrieval evaluation metrics (Precision@k, Recall@k, MRR, NDCG) and final RAG answer generation on top of retrieved & reranked documents.
