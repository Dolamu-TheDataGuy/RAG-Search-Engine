# Architecture & Developer Notes

Quick refresher for how the search engines, cache files, and CLI commands fit together.

## 1. Component & Class Map

- **Keyword engine** — `cli/lib/keyword_search.py`
  - `InvertedIndex`: tokenized/stemmed inverted index + TF, IDF, TF-IDF, and BM25 scoring.
  - Wired via `cli/keyword_search_cli.py`.
- **Semantic engine** — `cli/semantic_search.py`
  - `SemanticSearch`: embeds each movie as one vector (`"<title>: <description>"`) with `all-MiniLM-L6-v2` and ranks documents by cosine similarity.
  - `ChunkedSemanticSearch(SemanticSearch)`: splits each movie's `description` into overlapping 4-sentence chunks (`overlap=1`) and stores chunk vectors alongside parallel metadata.
  - Wired via `cli/semantic_search_cli.py`.
- **Shared utilities** — `cli/lib/search_utils.py`
  - `load_movies()`, `load_stopwords()`, BM25 defaults (`DEFAULT_SEARCH_LIMIT`, `BM25_K1`, `BM25_B`), and `CACHE_DIR`.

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

## 3. Cache Inventory

| Engine | Files | Location | Rebuilt when… |
|---|---|---|---|
| Keyword | `index.pkl`, `docmap.pkl`, `term_frequencies.pkl`, `doc_lengths.pkl` | Repo root `cache/` (`CACHE_DIR`) | `keyword_search_cli.py build` |
| Semantic (doc) | `movie_embeddings.npy` | Repo root `cache/` (`CACHE_DIR`) | File missing or row count ≠ `len(documents)` |
| Semantic (chunk) | `chunk_embeddings.npy`, `chunk_metadata.json` | Repo root `cache/` (`CACHE_DIR`) | Either file is missing |

## 4. Semantic CLI → Code Wiring (`cli/semantic_search_cli.py`)

| Subcommand | Calls | Uses |
|---|---|---|
| `verify` | `verify_model()` | `SemanticSearch` |
| `embed_text` / `embed_query` | `embed_text()` / `embed_query()` | `SemanticSearch.generate_embedding()` |
| `verify_embeddings` | `verify_embedding()` | `SemanticSearch.load_or_create_embeddings()` |
| `search` | `search_command()` | `SemanticSearch.search()` |
| `chunk` / `semantic_chunk` | `chunking_command()` / `semantic_chunk()` | Standalone chunking helpers |
| `embed_chunks` | `embed_chunks()` | `ChunkedSemanticSearch.load_or_create_chunk_embeddings()` |
| `search-chunked` | Inline in `semantic_search_cli.py` | `ChunkedSemanticSearch.search_chunks()` |

## 5. Status & Next Improvements

- **Recently completed** (see [`docs/chunked_search_review.md`](./chunked_search_review.md) for full before/after notes):
  - Implemented `ChunkedSemanticSearch.search_chunks()` and the `search-chunked` CLI command.
  - Fixed 1-based movie lookup (`document_map[movie_idx]`), unified all cache paths on `CACHE_DIR`, fixed stale-cache rebuild in `load_or_create_embeddings`, and hardened `semantic_chunk()` edge cases.
- **Optional next improvements:**
  1. Vectorize cosine similarity in `search_chunks()` using NumPy matrix multiplication for faster queries over large chunk sets.
  2. Update `search_chunks()` return type hint/docstring (`list[dict[str, Any]]`) and round score to 4 decimals (`round(float(score), 4)`).
  3. Validate `len(chunk_embeddings) == len(chunk_metadata)` when loading cached chunk files.
  4. Move toward **hybrid search** (fusing BM25 and semantic/chunked scores).
