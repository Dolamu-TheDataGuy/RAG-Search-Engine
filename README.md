# RAG-Search-Engine

> A from-scratch search engine that powers the **retrieval** half of Retrieval-Augmented Generation — finding the most relevant passages in a corpus so an LLM can answer with grounded context instead of guessing.

Built in pure Python over a sample **movies** corpus, it implements three retrieval strategies from first principles: **keyword search** (BM25), **semantic search** (document-level and sentence-chunked embeddings + cosine similarity), and a **hybrid** strategy that fuses the two.

---

## Table of contents

- [Why this project](#why-this-project)
- [What is RAG, and where does this fit?](#what-is-rag-and-where-does-this-fit)
- [The Search Engines Explained](#the-search-engines-explained)
  - [Engine Comparison at a Glance](#engine-comparison-at-a-glance)
  - [1. Keyword Search Engine (BM25)](#1-keyword-search-engine-bm25)
  - [2. Semantic Search Engine (Document & Chunked)](#2-semantic-search-engine-document--chunked)
  - [3. Hybrid Search Engine (Weighted, RRF & LLM Query Enhancement)](#3-hybrid-search-engine-weighted-rrf--llm-query-enhancement)
    - [A. Score Normalizer (`normalize`)](#a-score-normalizer-normalize--normalize_scores)
    - [B. Weighted Hybrid Search (`weighted-search`)](#b-weighted-hybrid-search-weighted-search--hybridsearchweighted_search)
    - [C. Reciprocal Rank Fusion (`rrf-search`)](#c-reciprocal-rank-fusion-rrf-search--hybridsearchrrf_search)
    - [D. LLM Query Enhancer Parsers (`--enhance`)](#d-llm-query-enhancer-parsers---enhance-under-rrf-search--enhance_query)
- [Project structure](#project-structure)
- [Getting started](#getting-started)
- [Data setup](#data-setup)
- [Usage — keyword search](#usage--keyword-search)
- [Usage — semantic search](#usage--semantic-search)
- [Usage — hybrid search & query enhancement](#usage--hybrid-search--query-enhancement)
- [Key concepts explained](#key-concepts-explained)
- [Caching](#caching)
- [Configuration](#configuration)
- [Roadmap](#roadmap)
- [Acknowledgements](#acknowledgements)

---

## Why this project

Most people reach for a library (`rank_bm25`, `faiss`, LangChain) and never see what happens underneath. This repo builds the retrieval layer **by hand** — the inverted index, the TF-IDF and BM25 maths, document and chunk embeddings, cosine similarity, sliding-window chunking, min-max score normalization, weighted & Reciprocal Rank Fusion (RRF) hybrid search, and LLM-powered query enhancement — so every moving part is visible and tunable. It's an educational, readable reference for *how search actually works* before the final RAG answer generation stage.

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

## The Search Engines Explained

This repository implements **three distinct search engines** — each solving a weakness of the previous one. You can run them independently to see how they behave on the exact same query, or combine them through the Hybrid engine.

```mermaid
flowchart TD
    Q["User Query"] --> KW["1️⃣ Keyword Engine<br/>InvertedIndex + BM25<br/>(Exact lexical matching)"]
    Q --> SEM["2️⃣ Semantic Engine<br/>all-MiniLM-L6-v2 + Cosine<br/>(Document & Chunked meaning)"]
    Q --> HYB["3️⃣ Hybrid Engine<br/>BM25 + Chunked Semantic<br/>(Weighted · RRF · LLM Enhance)"]

    KW --> OUT1["Fast exact-term ranking"]
    SEM --> OUT2["Concept & passage ranking"]
    HYB --> OUT3["Best of both worlds"]
```

### Engine Comparison at a Glance

| Dimension | 1️⃣ Keyword (`InvertedIndex`) | 2️⃣ Semantic — Document (`SemanticSearch`) | 2️⃣ Semantic — Chunked (`ChunkedSemanticSearch`) | 3️⃣ Hybrid (`HybridSearch`) |
|---|---|---|---|---|
| **How it matches** | Exact stemmed token overlap | Whole-document dense vector similarity | Best-matching 4-sentence chunk similarity | Fuses BM25 + Chunked Semantic (+ optional LLM query enhancement) |
| **Scoring signal** | BM25 (TF saturation + IDF + length norm) | Cosine similarity (`[-1, 1]`) | Max chunk cosine similarity per movie (`[-1, 1]`) | Weighted min-max score (`[0, 1]`) or Reciprocal Rank Fusion (`1 / (k + rank)`) |
| **Representation** | Inverted index + term counters (`*.pkl`) | 1 × 384-dim vector per movie (`.npy`) | Many 384-dim chunk vectors + metadata (`.npy` + `.json`) | Reuses both `index.pkl` and `chunk_embeddings.npy` |
| **Best at** | Actor names, exact titles, rare keywords, jargon | Broad theme / mood / paraphrase queries | Specific plot points buried inside long descriptions | Real-world queries mixing specific names, vague memories, and typos |
| **Blind spot** | Synonyms & paraphrases (`"film"` ≠ `"movie"`) | Diluted details in long plots; misses exact IDs/names | Still misses exact lexical names/titles | Slightly more latency & parameters (`--alpha`, `--k`, `--enhance`) |
| **CLI entry point** | `cli/keyword_search_cli.py` | `cli/semantic_search_cli.py` | `cli/semantic_search_cli.py` | `cli/hybrid_search_cli.py` |

<details>
<summary><strong>🔍 Interactive Example: See how each engine handles 3 different queries</strong></summary>

| Query Type | Example Query | Keyword (BM25) | Semantic (Chunked) | Hybrid (RRF + Enhance) |
|---|---|---|---|---|
| **Exact title / name** | `"Kaakha Anbuselvan"` | ✅ **Wins** — exact token hit | ⚠️ May drift to generic cop movies | ✅ **Wins** — BM25 rank #1 boosts it to the top |
| **Concept / paraphrase** | `"heist inside someone's subconscious"` | ❌ **Misses** if exact words aren't in the blurb | ✅ **Wins** — matches *Inception* & *Paprika* by meaning | ✅ **Wins** — semantic rank carries it to the top |
| **Vague / typo-heavy** | `"that bear movie where leo gets atacked"` | ❌ **Fails** — `"leo"` & `"atacked"` don't match | ⚠️ Partial match on `"bear"` | ✅ **Wins** — `--enhance rewrite` turns it into `"The Revenant Leonardo DiCaprio bear attack"`, unlocking both BM25 & Semantic! |

</details>

---

### 1. Keyword Search Engine (BM25)

**Files:** `cli/lib/keyword_search.py` · `cli/keyword_search_cli.py`

The keyword engine treats search as a **statistical text-matching problem**. Instead of scanning every movie on every query, it pre-builds an **inverted index** mapping every stemmed word to the set of movie IDs where it appears.

```mermaid
flowchart LR
    T["Movie<br/>title + description"] --> P["1. Preprocess<br/>lowercase · strip punctuation"]
    P --> S["2. Tokenize & Filter<br/>split · remove stopwords"]
    S --> ST["3. Porter Stemming<br/>running → run"]
    ST --> II["4. Inverted Index<br/>term → {doc_ids}<br/>+ TF & doc lengths"]
    II --> BM["5. BM25 Scoring<br/>BM25_TF(k1, b) × BM25_IDF"]
    BM --> R["Ranked Movies"]
```

- **Unranked lookup (`search`)** — tokenizes the query, intersects/looks up postings in `self.index`, and returns the first `limit` matching movies.
- **Statistical ranking (`bm25search`)** — scores documents using **Okapi BM25**, which improves on classic TF-IDF with two safeguards:
  - **Term-frequency saturation (`k1 = 1.5`)** — repeating a word 20 times doesn't give 20× the score.
  - **Document-length normalization (`b = 0.75`)** — long descriptions don't unfairly outrank concise ones.

<details>
<summary><strong>🧮 Peek under the hood: BM25 scoring formula used in <code>InvertedIndex</code></strong></summary>

For each stemmed query term $t$ and document $d$:

1. **BM25 IDF** (`get_bm25_idf`):
   $$\text{IDF}(t) = \ln\!\left(\frac{N - df(t) + 0.5}{df(t) + 0.5} + 1\right)$$
2. **BM25 TF** (`get_bm25_tf`):
   $$\text{TF}_{\text{BM25}}(d, t) = \frac{tf(d, t) \cdot (k_1 + 1)}{tf(d, t) + k_1 \cdot \left(1 - b + b \cdot \frac{|d|}{\text{avgdl}}\right)}$$
3. **Document score** (`bm25_search`):
   $$\text{Score}(d, Q) = \sum_{t \in Q} \text{TF}_{\text{BM25}}(d, t) \cdot \text{IDF}(t)$$

</details>

---

### 2. Semantic Search Engine (Document & Chunked)

**Files:** `cli/semantic_search.py` · `cli/semantic_search_cli.py`

The semantic engine treats search as **geometry in meaning space**. It uses the pretrained `all-MiniLM-L6-v2` sentence-transformer to encode text into **384-dimensional dense vectors**, where texts with similar meanings land close together even if they share zero words.

Two granularities are built in:

```mermaid
flowchart LR
    subgraph DOC["Document-Level (SemanticSearch)"]
        D["Full movie<br/>title: description"] --> DEM["Encode once<br/>all-MiniLM-L6-v2"]
        DEM --> DVEC["movie_embeddings.npy<br/>(N_movies × 384)"]
    end

    subgraph CHK["Chunk-Level (ChunkedSemanticSearch)"]
        D2["Movie description"] --> CH["Sentence sliding window<br/>4 sentences · 1 overlap"]
        CH --> CEM["Encode each chunk<br/>all-MiniLM-L6-v2"]
        CEM --> CVEC["chunk_embeddings.npy<br/>+ chunk_metadata.json"]
    end

    Q["User Query"] --> QE["Embed query<br/>(384-dim)"]
    QE --> DCOS["Cosine similarity"]
    DVEC --> DCOS
    DCOS --> DR["Top-k movies"]

    QE --> CCOS["Cosine similarity<br/>per chunk"]
    CVEC --> CCOS
    CCOS --> AGG["Max chunk score<br/>per movie_idx"]
    AGG --> CR["Top-k movies<br/>via document_map"]
```

| Mode | Class | How text is indexed | How a movie is scored | Why use it? |
|---|---|---|---|---|
| **Document-level** | `SemanticSearch` | Entire `"<title>: <description>"` compressed into **1 vector** | Direct cosine similarity with query vector | Fast, lightweight, great for overall movie vibe/theme |
| **Chunk-level** | `ChunkedSemanticSearch` | Description split into overlapping **4-sentence chunks** (`overlap=1`) | Cosine similarity against **every chunk**, keeping the **highest-scoring chunk** per movie | Prevents long plot summaries from diluting a single memorable scene or plot twist |

> [!TIP]
> `ChunkedSemanticSearch` is the semantic leg used inside `HybridSearch` because matching localized passages yields noticeably sharper retrieval on detailed queries.

---

### 3. Hybrid Search Engine (Weighted, RRF & LLM Query Enhancement)

**Files:** `cli/hybrid_search.py` · `cli/hybrid_search_cli.py`

The Hybrid engine (`HybridSearch`) combines the **precision of BM25** with the **meaning awareness of Chunked Semantic Search**. On initialization, it loads (or auto-builds) both `InvertedIndex` and `ChunkedSemanticSearch` from the unified `cache/` directory.

```mermaid
flowchart TD
    Q["User Query"] --> MODE{"CLI Subcommand"}

    MODE -- "normalize" --> NORM["normalize_scores()<br/>Min-Max scale → [0.0, 1.0]"]

    MODE -- "weighted-search" --> WPOOL["Fetch limit × 500 candidates<br/>from BM25 & Chunked Semantic"]
    WPOOL --> WNORM["Min-Max normalize<br/>both score lists"]
    WNORM --> WFUSE["hybrid_score(bm25, sem, α)<br/>α · bm25 + (1 - α) · sem"]
    WFUSE --> WOUT["Top-k Ranked Movies"]

    MODE -- "rrf-search" --> ENH{"--enhance flag?"}
    ENH -- "spell" --> E1["LLM Spell Fix<br/>(typos only)"]
    ENH -- "rewrite" --> E2["LLM Query Rewrite<br/>(concise search terms)"]
    ENH -- "expand" --> E3["LLM Query Expansion<br/>(synonyms & concepts)"]
    ENH -- "none" --> RPOOL["Fetch limit × 500 candidates<br/>from BM25 & Chunked Semantic"]
    E1 --> RPOOL
    E2 --> RPOOL
    E3 --> RPOOL
    RPOOL --> RFILT["Drop BM25 non-matches<br/>(bm25_score ≤ 0)"]
    RFILT --> RFUSE["rrf_score(rank, k)<br/>Σ 1 / (k + rank)"]
    RFUSE --> ROUT["Top-k Ranked Movies"]
```

Below is a visual breakdown of every component and CLI sub-parser inside `cli/hybrid_search_cli.py`.

---

#### A. Score Normalizer (`normalize` / `normalize_scores`)

**Why it exists:** BM25 scores are unbounded positive numbers (e.g., `0.0` to `18.7+`), whereas cosine similarity scores live in `[-1.0, 1.0]` (typically `0.1` to `0.8`). If you added them directly, BM25 would completely drown out semantic similarity.

**How it works (`normalize_scores(scores)`):** Applies **min-max normalization** to rescale any list of scores into `[0.0, 1.0]`:

$$\text{norm}(s_i) = \frac{s_i - \min(S)}{\max(S) - \min(S)}$$

- **Empty input (`[]`)** → returns `[]`.
- **All scores identical (`min == max`)** → returns `[1.0, 1.0, ...]` to avoid division by zero.

| Parser | Argument | Type / Default | Description |
|---|---|---|---|
| `normalize` | `scores` | `float` (`nargs="*"`) | Zero or more raw scores to normalize and print to 4 decimal places |

<details>
<summary><strong>🧪 Interactive Walkthrough: Trace <code>normalize</code> on real scores</strong></summary>

```bash
python hybrid_search_cli.py normalize 0.5 2.3 1.2 0.5 0.1
```

- `min = 0.1`, `max = 2.3`, range `= 2.2`
- `(0.5 - 0.1) / 2.2 = 0.1818`
- `(2.3 - 0.1) / 2.2 = 1.0000` *(highest score becomes `1.0`)*
- `(1.2 - 0.1) / 2.2 = 0.5000`
- `(0.5 - 0.1) / 2.2 = 0.1818`
- `(0.1 - 0.1) / 2.2 = 0.0000` *(lowest score becomes `0.0`)*

</details>

---

#### B. Weighted Hybrid Search (`weighted-search` / `HybridSearch.weighted_search`)

**How it works step by step:**
1. **Deep candidate retrieval** — queries both `_bm25_search(query, limit * 500)` and `semantic_search.search_chunks(query, limit * 500)` so strong matches from either engine aren't cut off early.
2. **Score normalization** — normalizes the BM25 scores and semantic scores independently into `[0.0, 1.0]` using `normalize_scores()`.
3. **Merge by movie `id`** — builds a unified candidate map keyed by `doc_id` (if a movie appeared in only one engine, its missing engine score defaults to `0.0`).
4. **Linear blending (`hybrid_score`)** — computes each movie's final score using `--alpha` ($\alpha \in [0, 1]$):

$$\text{hybrid\_score} = \alpha \cdot \text{bm25\_norm} + (1 - \alpha) \cdot \text{semantic\_norm}$$

```text
Pure Semantic                 Balanced                  Pure Keyword (BM25)
   α = 0.0 ◄────────────────── α = 0.5 ──────────────────► α = 1.0
(meaning only)             (50 / 50 blend)              (exact terms only)
```

| Parser | Argument / Flag | Type / Default | Description |
|---|---|---|---|
| `weighted-search` | `query` | `str` *(required)* | Search query string |
| | `--alpha` | `float` (default: `0.5`) | Weight given to BM25 (`1 - alpha` goes to semantic) |
| | `--limit` | `int` (default: `5`) | Maximum number of top results to return |

<details>
<summary><strong>🧮 Interactive Walkthrough: How <code>weighted-search</code> scores a movie</strong></summary>

Suppose `--alpha 0.5` and two movies appear in the candidate pools:

| Movie | Normalized BM25 | Normalized Semantic | Calculation (`0.5·BM25 + 0.5·Sem`) | Final Hybrid Score |
|---|---|---|---|---|
| **Inception** | `1.000` | `0.884` | `0.5(1.000) + 0.5(0.884)` | **`0.942`** 🥇 |
| **Paprika** | `0.712` | `0.850` | `0.5(0.712) + 0.5(0.850)` | **`0.781`** 🥈 |
| **Exact-title-only film** | `0.900` | `0.000` | `0.5(0.900) + 0.5(0.000)` | **`0.450`** |

- Raise `--alpha` (e.g., `0.7`) when exact names/keywords matter most.
- Lower `--alpha` (e.g., `0.3`) when conceptual/paraphrase matching matters most.

</details>

---

#### C. Reciprocal Rank Fusion (`rrf-search` / `HybridSearch.rrf_search`)

**Why RRF instead of weighted scores?** Min-max normalization can be distorted by a single extreme outlier score in BM25 or cosine similarity. **Reciprocal Rank Fusion (RRF)** sidesteps raw score scales entirely and combines **rank positions** (`#1`, `#2`, `#3`, …):

$$\text{RRF}(d) = \sum_{e \in \{\text{BM25}, \text{Semantic}\}} \frac{1}{k + \text{rank}_e(d)}$$

**How `rrf_search` works step by step:**
1. **Optional query enhancement** — if `--enhance` is supplied on the CLI, transforms the query first via `enhance_query()`.
2. **Deep candidate retrieval** — fetches `limit * 500` candidates from BM25 and chunked semantic search.
3. **Zero-score BM25 guard** — iterates BM25 results from rank `1` downward and **stops immediately** once `bm25_score <= 0`, ensuring movies with zero keyword matches never receive bogus BM25 rank credit.
4. **Rank fusion (`rrf_score`)** — assigns `1 / (k + rank)` for each engine that ranked the movie and sums both contributions when a movie appears in both lists (missing engine rank is recorded cleanly as `None`, never `0`).
5. **Sort & slice** — sorts descending by `rrf_score` and returns the top `limit` movies.

> [!NOTE]
> **What does `--k` (default `60`) control?**
> - **Smaller `k`** (e.g. `10`) → heavily rewards `#1`–`#3` rankings from a single engine.
> - **Larger `k`** (e.g. `60`–`100`) → flattens rank differences and favors **consensus** — movies ranked well by *both* BM25 and Semantic search beat a movie that ranked `#1` in only one engine.

| Parser | Argument / Flag | Type / Default | Description |
|---|---|---|---|
| `rrf-search` | `query` | `str` *(required)* | Search query string |
| | `--k` | `int` (default: `60`) | Rank smoothing constant in `1 / (k + rank)` |
| | `--limit` | `int` (default: `10`) | Maximum number of top results to return |
| | `--enhance` | `str` (choices: `spell`, `rewrite`, `expand`; default: `None`) | Optional LLM query enhancement mode before retrieval |

<details>
<summary><strong>🧮 Interactive Walkthrough: Consensus wins in RRF (<code>k = 60</code>)</strong></summary>

Compare two movies with `k = 60`:

- **Movie A** ranks `#1` in BM25, but isn't in the semantic top matches (`None`):
  $$\text{RRF}(A) = \frac{1}{60 + 1} = \mathbf{0.0164}$$
- **Movie B** ranks `#4` in BM25 **and** `#3` in Semantic:
  $$\text{RRF}(B) = \frac{1}{60 + 4} + \frac{1}{60 + 3} = 0.0156 + 0.0159 = \mathbf{0.0315}$$

**Result:** Movie B nearly doubles Movie A's RRF score because **both engines agreed** it was relevant — without ever needing to normalize incompatible raw scores!

</details>

<details>
<summary><strong>⚖️ Weighted Search vs. RRF Search — Which should I choose?</strong></summary>

| Criteria | `weighted-search` | `rrf-search` |
|---|---|---|
| **Uses raw score magnitudes?** | ✅ Yes (min-max normalized) | ❌ No (rank positions only) |
| **Sensitive to score outliers?** | ⚠️ Somewhat | ✅ Immune |
| **Tunable keyword/semantic bias?** | ✅ Directly via `--alpha` | ➖ Equal engine weight (tuned via `--k`) |
| **Supports LLM `--enhance`?** | ❌ Not wired on this parser | ✅ Built in (`spell`, `rewrite`, `expand`) |
| **Best default for general RAG** | Great when you want explicit α control | ⭐ **Recommended default** for robust fusion |

</details>

---

#### D. LLM Query Enhancer Parsers (`--enhance` under `rrf-search` / `enhance_query`)

Users rarely type clean search queries — they make typos, write conversational descriptions, or use different words than the movie plot summary. `rrf-search` includes an `--enhance` parser flag (`choices=["spell", "rewrite", "expand"]`) powered by `enhance_query(query, method)` in `cli/hybrid_search.py`.

```mermaid
flowchart LR
    RAW["Raw User Query"] --> PARSER{"--enhance<br/>argparse choices"}
    PARSER -- "spell" --> P1["Spell-fix prompt<br/>High-confidence typos only"]
    PARSER -- "rewrite" --> P2["Rewrite prompt<br/>Concise &lt;10-word search query"]
    PARSER -- "expand" --> P3["Expand prompt<br/>Synonyms & related concepts"]
    P1 --> LLM["OpenRouter API<br/>model: openrouter/free<br/>(OPENROUTER_API_KEY)"]
    P2 --> LLM
    P3 --> LLM
    LLM --> CHK{"Non-empty<br/>response?"}
    CHK -- "Yes" --> USE["Run rrf_search()<br/>with enhanced query"]
    CHK -- "No" --> FB["Fallback to original query"]
```

| `--enhance` Value | What the Parser Triggers | Strict Behavior / Prompt Rules | Example Transformation | Best Used When… |
|---|---|---|---|---|
| **`spell`** | Typo correction only | Fixes only clear, high-confidence spelling errors; preserves wording, word order, punctuation & capitalization; returns original if unsure | `"incepshun dreem hiest"` → `"inception dream heist"` | Queries have misspellings that break BM25 exact matching |
| **`rewrite`** | Conversational → keyword-rich search query | Uses movie & genre knowledge (`horror = scary`, `animation = cartoon`), keeps it under 10 words, Google-style, no boolean logic | `"that bear movie where leo gets attacked"` → `"The Revenant Leonardo DiCaprio bear attack"` | Users describe a movie vaguely or from memory |
| **`expand`** | Synonym & concept expansion | Generates relevant synonyms and related terms likely to appear in movie descriptions | `"scary bear movie"` → `"scary horror grizzly bear movie terrifying film"` | Queries are short/broad and need higher recall across varied phrasing |

<details>
<summary><strong>✨ Interactive Try-It Cards: Exact CLI commands for all 3 enhancer modes</strong></summary>

**1. Spell correction (`--enhance spell`)**
```bash
python hybrid_search_cli.py rrf-search "incepshun dreem hiest" --enhance spell --limit 5
```
*Fixes typos before BM25 tokenization so stemmed tokens match `index.pkl` cleanly.*

**2. Query rewriting (`--enhance rewrite`)**
```bash
python hybrid_search_cli.py rrf-search "movie about bear in london with marmalade" --enhance rewrite --limit 5
```
*Transforms conversational phrasing into concrete searchable entities (`Paddington London marmalade`) that fire on both BM25 and semantic vectors.*

**3. Query expansion (`--enhance expand`)**
```bash
python hybrid_search_cli.py rrf-search "action movie with bear" --enhance expand --limit 5
```
*Broadens vocabulary (`action thriller bear chase fight adventure`) to surface relevant descriptions that use different synonyms.*

> **Graceful fallback:** If the LLM returns an empty response, `cli/hybrid_search_cli.py` logs a message and seamlessly falls back to searching with your original query. (Requires `OPENROUTER_API_KEY` in `.env` — see [Optional LLM setup](#optional-llm-setup-for-query-enhancement).)

</details>

For internal class layouts, full method/function references, attribute schemas, and chronological bug-fix & lessons-learned notes, see [`docs/Architecture_Lesson_Learnt.md`](./docs/Architecture_Lesson_Learnt.md).

---

## Project structure

```
RAG-Search-Engine/
├── cli/
│   ├── keyword_search_cli.py     # CLI for keyword search (build, search, tf, idf, bm25…)
│   ├── semantic_search_cli.py    # CLI for semantic search (embed, search, chunk, embed-chunks, search-chunked…)
│   ├── semantic_search.py        # SemanticSearch & ChunkedSemanticSearch: embeddings, cosine, chunking, chunked search
│   ├── hybrid_search_cli.py      # CLI for hybrid search (normalize, weighted-search, rrf-search + --enhance)
│   ├── hybrid_search.py          # HybridSearch (weighted & RRF), normalize_scores, hybrid_score, rrf_score, enhance_query
│   ├── test_llm.py               # Standalone smoke test for OpenRouter LLM connectivity
│   └── lib/
│       ├── keyword_search.py     # InvertedIndex: TF, IDF, TF-IDF, BM25
│       ├── search_utils.py       # Shared paths (CACHE_DIR), constants & data loaders (movies.json, stopwords)
│       └── __init__.py
├── docs/
│   ├── Architecture_Lesson_Learnt.md  # Unified architecture reference, review notes, bug fixes & lessons learned
│   └── chunked_search_review.md       # Original standalone chunked-search review (merged into Architecture_Lesson_Learnt.md)
├── data/                         # Corpus + stopwords (you provide — see Data setup)
│   ├── movies.json               #   not committed (.gitignore)
│   └── stopwords.txt
├── cache/                        # Auto-generated index & embeddings (git-ignored)
├── .env                          # Local API key (OPENROUTER_API_KEY, git-ignored — required for --enhance / test_llm.py)
├── .github/workflows/demo.yml    # CI scaffold
├── pyproject.toml                # Dependencies (Python ≥ 3.12) & mypy config
├── uv.lock                       # Locked dependency versions (git-ignored)
└── README.md
```

> **Note:** the CLIs import their siblings (`from lib...`, `from semantic_search...`, `from hybrid_search...`), so run them **from inside the `cli/` directory** (or via `uv run cli/<script>.py`, which adds `cli/` to `sys.path[0]`).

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
pip install nltk==3.9.1 "numpy>=2.4.4" openai==2.44.0 python-dotenv==1.1.0 "sentence-transformers>=5.4.0"
```

Dependencies and their roles:

- **nltk** — the Porter stemmer used in the keyword tokenizer.
- **numpy** — vector maths for cosine similarity and embedding storage.
- **sentence-transformers** — the `all-MiniLM-L6-v2` model for semantic embeddings (downloaded automatically on first run).
- **openai** — OpenAI-compatible client pointed at OpenRouter (`https://openrouter.ai/api/v1`) for LLM query enhancement (`--enhance`) and `cli/test_llm.py`.
- **python-dotenv** — loads `OPENROUTER_API_KEY` from your local `.env` file.

### Optional LLM setup (for query enhancement)

Keyword, semantic, and non-enhanced hybrid searches run completely locally with no API key. To use `rrf-search --enhance {spell,rewrite,expand}` or `cli/test_llm.py`, add an OpenRouter API key to a `.env` file at the repository root (`.env` is git-ignored):

```env
OPENROUTER_API_KEY=your_openrouter_api_key_here
```

You can verify connectivity with:

```bash
uv run cli/test_llm.py
```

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

## Usage — hybrid search & query enhancement

Run from `cli/` (or via `uv run cli/hybrid_search_cli.py ...`). `HybridSearch` automatically loads or builds both the inverted index (`cache/index.pkl`) and chunked semantic embeddings (`cache/chunk_embeddings.npy`) on initialization. For formulas, Mermaid flows, and interactive walkthroughs of every parser, see [3. Hybrid Search Engine](#3-hybrid-search-engine-weighted-rrf--llm-query-enhancement).

| Command | What it does | Example |
|---|---|---|
| `normalize [scores ...]` | Min-max normalize a list of float scores into `[0.0, 1.0]` | `python hybrid_search_cli.py normalize 0.5 2.3 1.2 0.5 0.1` |
| `weighted-search <query> [--alpha F] [--limit N]` | **Weighted hybrid search** fusing normalized BM25 and chunked semantic scores (defaults: `--alpha 0.5`, `--limit 5`) | `python hybrid_search_cli.py weighted-search "dream heist" --alpha 0.5 --limit 5` |
| `rrf-search <query> [--k N] [--limit N] [--enhance MODE]` | **Reciprocal Rank Fusion hybrid search** combining BM25 & semantic ranks (defaults: `--k 60`, `--limit 10`), with optional LLM query enhancement (`spell`, `rewrite`, `expand`) | `python hybrid_search_cli.py rrf-search "that bear movie with leo" --k 60 --limit 5 --enhance rewrite` |

### Weighted hybrid search example

```text
$ python hybrid_search_cli.py weighted-search "dream heist" --alpha 0.5 --limit 3
1. Inception
 Hybrid Score: 0.942
 BM25: 1.000 Semantic: 0.884
 A thief who steals corporate secrets through dream-sharing technology is given the inverse task of...
2. Paprika
 Hybrid Score: 0.781
 BM25: 0.712 Semantic: 0.850
 When a machine that allows therapists to enter their patients' dreams is stolen, all hell breaks...
3. The Cell
 Hybrid Score: 0.654
 BM25: 0.580 Semantic: 0.728
 A psychologist enters the mind of a comatose serial killer in order to learn where he has hidden...
```

- `--alpha` controls the balance: `1.0` = pure BM25 keyword search, `0.0` = pure chunked semantic search, `0.5` = equal weight.

### RRF hybrid search & LLM query enhancement example

```text
$ python hybrid_search_cli.py rrf-search "that bear movie where leo gets attacked" --k 60 --limit 3 --enhance rewrite
Enhanced query (rewrite):  'that bear movie where leo gets attacked' -> 'The Revenant Leonardo DiCaprio bear attack
1. The Revenant
 RRF Score: 0.033
 BM25 Rank: 1, Semantic Rank: 1
 A frontiersman on a fur trading expedition in the 1820s fights for survival after being mauled by...
```

Supported `--enhance` modes (powered by `enhance_query()` via OpenRouter's `openrouter/free` model):
- **`spell`** — fixes clear, high-confidence spelling typos without rewriting or reordering words.
- **`rewrite`** — rewrites vague conversational queries into a concise (<10 words), specific movie search query.
- **`expand`** — appends relevant synonyms and related concepts that may appear in movie descriptions.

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

**Score normalization (`normalize_scores`)** — BM25 scores are unbounded positive floats while cosine similarities live in `[-1, 1]`. Min-max normalization rescales any score list to `[0.0, 1.0]` (`(s - min) / (max - min)`, returning all `1.0` when scores are identical and `[]` when empty) so both engines can be combined on a common scale.

**Weighted hybrid fusion (`hybrid_score` / `weighted_search`)** — combines min-max normalized BM25 and chunked semantic scores linearly: `alpha * bm25_score + (1 - alpha) * semantic_score`. Simple and interpretable, though sensitive to score distribution outliers.

**Reciprocal Rank Fusion (`rrf_score` / `rrf_search`)** — ignores raw score scales altogether and fuses **rank positions** instead: `sum(1 / (k + rank))` across engines (default `k=60`). Zero-score BM25 documents are filtered out before ranking so non-matching movies never receive spurious BM25 rank credit, and unranked engines record `None` instead of `0`.

**LLM query enhancement (`enhance_query`)** — improves recall and precision before retrieval by calling an LLM (via OpenRouter using the OpenAI Python SDK) to fix typos (`spell`), rewrite vague natural-language queries into concrete search terms (`rewrite`), or add domain synonyms (`expand`).

---

## Caching

All three engines cache their expensive work in the single unified **`cache/`** directory at the repository root (`CACHE_DIR` in `cli/lib/search_utils.py`), creating it automatically if needed so commands work consistently from any working directory:

- **Keyword** → `cache/index.pkl`, `cache/docmap.pkl`, `cache/term_frequencies.pkl`, `cache/doc_lengths.pkl` (built via `keyword_search_cli.py build`, or auto-built by `HybridSearch` if `index.pkl` is missing).
- **Semantic (document)** → `cache/movie_embeddings.npy` (auto-built via `search` / `verify_embeddings`; automatically rebuilt if missing or stale when corpus size changes).
- **Semantic (chunked)** → `cache/chunk_embeddings.npy`, `cache/chunk_metadata.json` (auto-built via `embed-chunks` / `search-chunked` / `HybridSearch` whenever either file is missing).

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

Hybrid search & LLM enhancement defaults live in `cli/hybrid_search.py` and `cli/hybrid_search_cli.py`:

| Setting | Default | Where |
|---|---|---|
| Weighted fusion weight (`--alpha`) | `0.5` (`0.0` = semantic only, `1.0` = BM25 only) | `hybrid_score` / `cli/hybrid_search_cli.py` |
| Weighted search result limit (`--limit`) | `5` (retrieves `limit * 500` candidates per leg) | `HybridSearch.weighted_search` / `cli/hybrid_search_cli.py` |
| RRF rank smoothing constant (`--k`) | `60` | `rrf_score` / `HybridSearch.rrf_search` / `cli/hybrid_search_cli.py` |
| RRF search result limit (`--limit`) | `10` (retrieves `limit * 500` candidates per leg) | `HybridSearch.rrf_search` / `cli/hybrid_search_cli.py` |
| Query enhancement (`--enhance`) | `None` (choices: `spell`, `rewrite`, `expand`) | `enhance_query` / `cli/hybrid_search_cli.py` |
| LLM endpoint & model | `https://openrouter.ai/api/v1` (`openrouter/free`, key via `OPENROUTER_API_KEY`) | `enhance_query` (`cli/hybrid_search.py`) & `cli/test_llm.py` |

---

## Roadmap

- **Reranking stage** — add cross-encoder or LLM-based reranking over top hybrid candidates to sharpen top-k precision.
- **Generation stage** — close the RAG loop by feeding top retrieved movie passages into an LLM prompt to compose grounded answers with citations.
- **Performance & hardening** — vectorize cosine similarity in `search_chunks()` with NumPy matrix multiplication, filter zero-score documents directly inside `InvertedIndex.bm25_search()`, validate `len(chunk_embeddings) == len(chunk_metadata)` on cache load, and standardize CLI subcommand naming (`_` vs `-`).
- **Tests & CI** — the workflow (`.github/workflows/demo.yml`) is currently a placeholder; wire it to run a real test suite.
- **Evaluation** — add retrieval metrics (precision@k, recall@k, MRR) to compare keyword, document semantic, chunked semantic, weighted hybrid, RRF hybrid, and enhanced-query retrieval on the same benchmark queries.

---

## Acknowledgements

- Built as a hands-on study of information retrieval and the retrieval foundations of RAG.
- Uses [`sentence-transformers`](https://www.sbert.net/) (`all-MiniLM-L6-v2`) for embeddings, [`nltk`](https://www.nltk.org/) for stemming, and [`openai`](https://github.com/openai/openai-python) + [OpenRouter](https://openrouter.ai/) for LLM query enhancement.

---

*Maintained by [Dolamu-TheDataGuy](https://github.com/Dolamu-TheDataGuy).*
