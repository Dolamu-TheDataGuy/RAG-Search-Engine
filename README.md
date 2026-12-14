# RAG-Search-Engine

> A from-scratch search engine that powers the **retrieval** half of Retrieval-Augmented Generation — finding the most relevant passages in a corpus so an LLM can answer with grounded context instead of guessing.

Built in pure Python over a sample **movies** corpus, it implements three retrieval strategies from first principles: **keyword search** (BM25), **semantic search** (document-level and sentence-chunked embeddings + cosine similarity), and a **hybrid** strategy that fuses the two.

---

## Table of contents

- [Why this project](#why-this-project)
- [What is RAG, and where does this fit?](#what-is-rag-and-where-does-this-fit)
- [The three retrieval strategies](#the-three-retrieval-strategies)
- [How it works](#how-it-works)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Data setup](#data-setup)
- [Usage — keyword search](#usage--keyword-search)
- [Usage — semantic search](#usage--semantic-search)
- [Key concepts explained](#key-concepts-explained)
- [Caching](#caching)
- [Configuration](#configuration)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## Why this project

Most people reach for a library (`rank_bm25`, `faiss`, LangChain) and never see what happens underneath. This repo builds the retrieval layer **by hand** — the inverted index, the TF-IDF and BM25 maths, document and chunk embeddings, cosine similarity, and sliding-window chunking — so every moving part is visible and tunable. It's an educational, readable reference for *how search actually works* before the LLM ever gets involved.

---

## What is RAG, and where does this fit?

**Retrieval-Augmented Generation (RAG)** improves an LLM's answers by first *retrieving* relevant context from a knowledge base and feeding it into the prompt, so the model reasons over real source material rather than only its training data. A RAG pipeline has two halves:

```mermaid
flowchart LR
    Q[User query] --> R
    subgraph RET["🔎 Retrieval — THIS REPO"]
        direction TB
        C[(Corpus)] --> IDX[Index / embeddings]
        R[Search:<br/>keyword · semantic · hybrid] --> TOP[Top-k relevant docs]
        IDX --> R
    end
    TOP --> GEN["🧠 Generation<br/>(LLM composes the answer)"]
    GEN --> A[Grounded answer]
```

**This repository implements the retrieval half** — the part responsible for turning a query into the most relevant documents. Retrieval quality is the ceiling on RAG quality: if the right passage isn't retrieved, no LLM can use it. Getting this layer right is the point.

---

## The three retrieval strategies

| Strategy | Finds matches by… | Strength | Weakness | Status |
|---|---|---|---|---|
| **Keyword (BM25)** | Exact term overlap, ranked statistically | Precise on names, titles, jargon; fast; explainable | Blind to synonyms & meaning ("film" ≠ "movie") | ✅ Built |
| **Semantic (doc & chunked)** | Meaning, via dense document and sentence-chunk embeddings | Understands paraphrase, concepts & localized passages | Can miss exact keywords; needs a model | ✅ Built |
| **Hybrid** | Fusing both scores | Best of both — precision **and** meaning | More moving parts to tune | 🚧 Roadmap |

The two implemented strategies are deliberately complementary — which is exactly why the hybrid layer (combining them) is the natural next step.

---

## How it works

### Keyword pipeline (BM25)

```mermaid
flowchart LR
    T["Raw text"] --> P["Preprocess<br/>lowercase + strip punctuation"]
    P --> S["Tokenize + remove stopwords"]
    S --> ST["Porter stemming<br/>running → run"]
    ST --> II["Inverted index<br/>term → doc IDs"]
    II --> BM["BM25 ranking<br/>TF · IDF · length norm"]
    BM --> R["Ranked results"]
```

Every document (`title` + `description`) is normalised, stemmed, and added to an **inverted index** that maps each term to the documents containing it, along with per-document term frequencies and lengths. At query time, BM25 scores each candidate document and returns the top results.

### Semantic pipelines (document-level & chunk-level)

Semantic retrieval supports two granularities using the `all-MiniLM-L6-v2` sentence-transformer (384-dimensional vectors):

```mermaid
flowchart LR
    subgraph DOC["Document-level (SemanticSearch)"]
        D["Documents<br/>title + description"] --> DEM["Embed documents<br/>all-MiniLM-L6-v2"]
        DEM --> DVEC["movie_embeddings.npy<br/>(N_docs × 384)"]
    end

    subgraph CHK["Chunk-level (ChunkedSemanticSearch)"]
        D2["Descriptions"] --> CH["Sentence chunking<br/>4 sentences · 1 overlap"]
        CH --> CEM["Embed chunks<br/>all-MiniLM-L6-v2"]
        CEM --> CVEC["chunk_embeddings.npy<br/>+ chunk_metadata.json"]
    end

    Q["Query"] --> QE["Embed query<br/>(384-dim)"]
    QE --> DCOS["Cosine similarity"]
    DVEC --> DCOS
    DCOS --> DR["Ranked movies"]

    QE --> CCOS["Cosine similarity<br/>per chunk"]
    CVEC --> CCOS
    CCOS --> AGG["Best chunk score<br/>per movie_idx"]
    AGG --> CR["Ranked movies<br/>via document_map"]
```

- **Document-level (`SemanticSearch`)** — encodes each movie as `"<title>: <description>"` into a single 384-dim vector (`cache/movie_embeddings.npy`), then ranks movies by cosine similarity against the embedded query.
- **Chunk-level (`ChunkedSemanticSearch`)** — splits each movie's `description` into overlapping 4-sentence windows (`max_chunk_size=4`, `overlap=1`) via `semantic_chunk()`, embeds every chunk into `cache/chunk_embeddings.npy`, and writes parallel metadata to `cache/chunk_metadata.json` (`movie_idx`, `chunk_idx`, `total_chunks`). At query time (`search-chunked`), every chunk is scored against the query vector, each movie takes its **highest-scoring chunk**, and movie details are resolved by ID through `document_map`.

For internal class layouts, attribute schemas, and review notes on chunked search, see [`docs/architecture.md`](./docs/architecture.md) and [`docs/chunked_search_review.md`](./docs/chunked_search_review.md).

---

## Project structure

```
RAG-Search-Engine/
├── cli/
│   ├── keyword_search_cli.py     # CLI for keyword search (build, search, tf, idf, bm25…)
│   ├── semantic_search_cli.py    # CLI for semantic search (embed, search, chunk, embed-chunks, search-chunked…)
│   ├── semantic_search.py        # SemanticSearch & ChunkedSemanticSearch: embeddings, cosine, chunking, chunked search
│   └── lib/
│       ├── keyword_search.py     # InvertedIndex: TF, IDF, TF-IDF, BM25
│       ├── search_utils.py       # Shared paths (CACHE_DIR), constants & data loaders (movies.json, stopwords)
│       └── __init__.py
├── docs/
│   ├── architecture.md           # Developer notes: class map, data structures, cache inventory
│   └── chunked_search_review.md  # Detailed review notes & fixes for chunked semantic search
├── data/                         # Corpus + stopwords (you provide — see Data setup)
│   ├── movies.json               #   not committed (.gitignore)
│   └── stopwords.txt
├── cache/                        # Auto-generated index & embeddings (git-ignored)
├── .github/workflows/demo.yml    # CI scaffold
├── pyproject.toml                # Dependencies (Python ≥ 3.12)
├── uv.lock                       # Locked dependency versions
└── README.md
```

> **Note:** the CLIs import their siblings (`from lib...`, `from semantic_search...`), so run them **from inside the `cli/` directory** (shown throughout below).

---

## Getting started

**Prerequisites:** Python 3.12+.

This project uses [`uv`](https://docs.astral.sh/uv/) (a `uv.lock` is included), but plain `pip` works too.

```bash
# 1. Clone
git clone https://github.com/Dolamu-TheDataGuy/RAG-Search-Engine.git
cd RAG-Search-Engine

# 2a. With uv (recommended)
uv sync

# 2b. …or with pip + a virtual environment
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
pip install nltk==3.9.1 "numpy>=2.4.4" "sentence-transformers>=5.4.0"
```

Dependencies and their roles:

- **nltk** — the Porter stemmer used in the keyword tokenizer.
- **numpy** — vector maths for cosine similarity and embedding storage.
- **sentence-transformers** — the `all-MiniLM-L6-v2` model for semantic embeddings (downloaded automatically on first run).

---

## Data setup

The corpus and stopwords live in `data/` and are **git-ignored**, so you provide them locally.

**`data/movies.json`** — a JSON object with a top-level `movies` array; each record needs an `id`, `title`, and `description`:

```json
{
  "movies": [
    {
      "id": 1,
      "title": "Inception",
      "description": "A thief who steals corporate secrets through dream-sharing technology..."
    },
    {
      "id": 2,
      "title": "The Matrix",
      "description": "A hacker discovers reality is a simulation and joins a rebellion..."
    }
  ]
}
```

**`data/stopwords.txt`** — one stopword per line (common words filtered out before indexing):

```
the
a
an
of
and
```

---

## Usage — keyword search

Run from the `cli/` directory. **Build the index once** before searching:

```bash
cd cli
python keyword_search_cli.py build
```

| Command | What it does | Example |
|---|---|---|
| `build` | Build & cache the inverted index | `python keyword_search_cli.py build` |
| `search <query>` | Inverted-index token match | `python keyword_search_cli.py search "space war"` |
| `bm25search <query> [limit]` | **Full BM25 ranked search** | `python keyword_search_cli.py bm25search "space war" 5` |
| `tf <doc_id> <term>` | Term frequency in a document | `python keyword_search_cli.py tf 1 dream` |
| `idf <term>` | Inverse document frequency | `python keyword_search_cli.py idf dream` |
| `tfidf <doc_id> <term>` | TF-IDF score | `python keyword_search_cli.py tfidf 1 dream` |
| `bm25idf <term>` | BM25 IDF component | `python keyword_search_cli.py bm25idf dream` |
| `bm25tf <doc_id> <term> [k1] [b]` | BM25 TF component (tunable) | `python keyword_search_cli.py bm25tf 1 dream 1.5 0.75` |

Example output:

```text
$ python keyword_search_cli.py bm25search "dream heist" 3
1. (1) Inception (Score: 8.42)
2. (7) Paprika (Score: 5.11)
3. (12) The Cell (Score: 3.98)
```

The `search` command does a fast, unranked token match; `bm25search` returns statistically **ranked** results — that's the one you want for real retrieval.

---

## Usage — semantic search

Also run from `cli/`. Both `search` and `search-chunked` build and cache their respective embeddings automatically on first run.

| Command | What it does | Example |
|---|---|---|
| `verify` | Confirm the model loads & show max sequence length | `python semantic_search_cli.py verify` |
| `embed_text <text>` | Embed arbitrary text & inspect its vector | `python semantic_search_cli.py embed_text "a movie about dreams"` |
| `verify_embeddings` | Build/load document embeddings & report matrix shape | `python semantic_search_cli.py verify_embeddings` |
| `embed_query <query>` | Embed a query & inspect its vector | `python semantic_search_cli.py embed_query "heist thriller"` |
| `search <query> [--limit N]` | **Document-level semantic ranked search** | `python semantic_search_cli.py search "movie about dreams" --limit 5` |
| `chunk <text> [--chunk-size N] [--overlap N]` | Fixed-size word chunking (defaults: `200`, `20`) | `python semantic_search_cli.py chunk "long text..." --chunk-size 200 --overlap 20` |
| `semantic-chunk <text> [--max-chunk-size N] [--overlap N]` | Sentence-aware chunking (defaults: `4`, `0`) | `python semantic_search_cli.py semantic-chunk "Sentence one. Sentence two." --max-chunk-size 4 --overlap 1` |
| `embed-chunks` | Build/load sentence-chunk embeddings & metadata | `python semantic_search_cli.py embed-chunks` |
| `search-chunked <query> [--limit N]` | **Chunk-level semantic ranked search** | `python semantic_search_cli.py search-chunked "movie about dreams" --limit 5` |

### Document-level search example

```text
$ python semantic_search_cli.py search "movie about dreams" --limit 3
1. Inception (Similarity: 0.6421)
 A thief who steals corporate secrets through dream-sharing technology...
2. Paprika (Similarity: 0.5893)
 A device that lets therapists enter patients' dreams...
3. The Cell (Similarity: 0.5210)
 A psychologist enters the mind of a comatose serial killer...
```

Notice this returns *Inception* for "movie about dreams" **without the exact word "dream" needing to match literally** — that's semantic matching doing what keyword search can't.

### Chunking, chunk embedding & chunked search example

```text
$ python semantic_search_cli.py semantic-chunk "First sentence. Second sentence. Third sentence. Fourth sentence. Fifth sentence." --max-chunk-size 3 --overlap 1
Semantically chunking 81 characters
1. First sentence. Second sentence. Third sentence.

2. Third sentence. Fourth sentence. Fifth sentence.

$ python semantic_search_cli.py embed-chunks
Generated 23841 chunked embeddings

$ python semantic_search_cli.py search-chunked "heist inside someone's subconscious" --limit 3

1. Inception (score: 0.6840)
   A thief who steals corporate secrets through dream-sharing technology is given the inverse task of...

2. Paprika (score: 0.6120)
   When a machine that allows therapists to enter their patients' dreams is stolen, all hell breaks...

3. The Cell (score: 0.5490)
   A psychologist enters the mind of a comatose serial killer in order to learn where he has hidden...
```

`search-chunked` matches your query against every 4-sentence chunk across the corpus and ranks each movie by its **highest-scoring chunk**, which helps surface specific scenes or plot points that can get diluted in a whole-document vector.

---

## Key concepts explained

**Tokenization pipeline** — raw text becomes searchable tokens through: lowercase → strip punctuation → split → remove stopwords → **Porter stemming**. Stemming collapses `running`, `runs`, `ran` → `run`, so a query matches regardless of word form.

**Inverted index** — a map from each term to the set of documents containing it (plus term frequencies and document lengths). It's what makes keyword lookup fast instead of scanning every document.

**TF-IDF** — **Term Frequency × Inverse Document Frequency**. Rewards terms that appear often *in a document* (TF) but discounts terms that appear *everywhere in the corpus* (IDF), so common words don't dominate.

**BM25** — the modern, stronger successor to TF-IDF. It adds two tunable knobs:
- **`k1` (default 1.5)** — term-frequency saturation: after a few occurrences, more repetitions add little.
- **`b` (default 0.75)** — length normalisation: prevents long documents from scoring unfairly high.

**Embeddings & cosine similarity** — the sentence-transformer maps text into a 384-dimensional vector where *meaning* becomes geometric closeness. Cosine similarity measures the angle between two vectors (`1.0` = identical direction, `0.0` = unrelated), ranking documents or chunks by how close their meaning is to the query.

**Chunking** — long documents are split into smaller passages so retrieval returns focused context and avoids diluting specific details inside a single embedding vector. Two sliding-window strategies are implemented:
- **Fixed-size word chunking (`chunk`)** — splits on whitespace into chunks of `chunk_size` words, advancing by `chunk_size - overlap` so neighbouring chunks share context.
- **Semantic / sentence-aware chunking (`semantic-chunk`)** — splits on sentence boundaries (`.`, `!`, `?`) and groups up to `max_chunk_size` sentences per chunk, advancing by `max_chunk_size - overlap`. Validates bounds (`max_chunk_size > 0`, `0 <= overlap < max_chunk_size`), preserves short/single-sentence descriptions without dropping them, and stops cleanly once the end of the text is reached so no redundant overlap-only trailing chunk is emitted.

**Chunk embeddings & chunked search (`ChunkedSemanticSearch`)** — embeds each movie's description as overlapping 4-sentence chunks (`overlap=1`) into a flat matrix `chunk_embeddings` alongside a parallel `chunk_metadata` list (`{"movie_idx", "chunk_idx", "total_chunks"}`) maintaining a strict 1-to-1 row alignment (`chunk_embeddings[i]` ↔ `chunk_metadata[i]`). During `search_chunks()`, cosine similarity is computed for every chunk, aggregated by keeping the **maximum chunk score per movie ID**, and resolved back to the source movie via `document_map[movie_idx]`.

---

## Caching

All three engines cache their expensive work in the single unified **`cache/`** directory at the repository root (`CACHE_DIR` in `cli/lib/search_utils.py`), creating it automatically if needed so commands work consistently from any working directory:

- **Keyword** → `cache/index.pkl`, `cache/docmap.pkl`, `cache/term_frequencies.pkl`, `cache/doc_lengths.pkl` (built via `keyword_search_cli.py build`).
- **Semantic (document)** → `cache/movie_embeddings.npy` (auto-built via `search` / `verify_embeddings`; automatically rebuilt if missing or stale when corpus size changes).
- **Semantic (chunked)** → `cache/chunk_embeddings.npy`, `cache/chunk_metadata.json` (auto-built via `embed-chunks` / `search-chunked` whenever either file is missing).

Delete the relevant cache files to force a full rebuild after editing `data/movies.json`.

---

## Configuration

Shared defaults live in `cli/lib/search_utils.py`:

| Setting | Default | Meaning |
|---|---|---|
| `DEFAULT_SEARCH_LIMIT` | `5` | Results returned when no limit is given |
| `BM25_K1` | `1.5` | BM25 term-frequency saturation |
| `BM25_B` | `0.75` | BM25 length normalisation |
| `CACHE_DIR` | `<repo_root>/cache` | Unified cache directory for keyword, document, and chunk artifacts |

Semantic & chunking defaults live in `cli/semantic_search.py` and `cli/semantic_search_cli.py`:

| Setting | Default | Where |
|---|---|---|
| Embedding model | `all-MiniLM-L6-v2` (384-dim) | `SemanticSearch.__init__` / `ChunkedSemanticSearch.__init__` |
| Corpus chunking window | `max_chunk_size=4`, `overlap=1` (sentences) | `ChunkedSemanticSearch.build_chunk_embeddings` |
| CLI fixed chunking (`chunk`) | `--chunk-size 200`, `--overlap 20` (words) | `cli/semantic_search_cli.py` |
| CLI sentence chunking (`semantic-chunk`) | `--max-chunk-size 4`, `--overlap 0` (sentences) | `cli/semantic_search_cli.py` |
| CLI semantic search (`search`, `search-chunked`) | `--limit 5` | `cli/semantic_search_cli.py` |

---

## Roadmap

- **Hybrid search** — fuse BM25 and semantic/chunked scores into one ranking using **Reciprocal Rank Fusion (RRF)** or weighted score combination (e.g. `α · normalized_bm25 + (1 − α) · cosine`). Both engines already share `CACHE_DIR` and align on movie IDs (`docmap` / `document_map`), so the fusion layer plugs directly on top.
- **Chunked search performance & hardening** — vectorize cosine similarity in `search_chunks()` with NumPy matrix multiplication, validate `len(chunk_embeddings) == len(chunk_metadata)` on cache load, and standardize CLI subcommand naming (`_` vs `-`).
- **Generation stage** — close the RAG loop by feeding retrieved passages to an LLM to compose grounded answers.
- **Tests & CI** — the workflow (`.github/workflows/demo.yml`) is currently a placeholder; wire it to run a real test suite.
- **Evaluation** — add retrieval metrics (precision@k, recall@k, MRR) to compare keyword, document semantic, chunked semantic, and hybrid retrieval on the same queries.

---

## Acknowledgements

- Built as a hands-on study of information retrieval and the retrieval foundations of RAG.
- Uses [`sentence-transformers`](https://www.sbert.net/) (`all-MiniLM-L6-v2`) for embeddings and [`nltk`](https://www.nltk.org/) for stemming.

---

*Maintained by [Dolamu-TheDataGuy](https://github.com/Dolamu-TheDataGuy).*
