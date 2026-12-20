"""Semantic search engine, chunked embedding builder, and CLI helper functions.

Provides two embedding-based search classes built on ``sentence-transformers``:
- ``SemanticSearch``: Embeds each movie as a single ``"<title>: <description>"``
  vector and ranks documents by cosine similarity.
- ``ChunkedSemanticSearch``: Subclasses ``SemanticSearch`` to split movie
  descriptions into overlapping sentence chunks and embed each chunk separately
  with parallel metadata linking chunks back to their source movies.

Cached artifacts (stored under ``CACHE_DIR`` from ``lib.search_utils``):
- ``cache/movie_embeddings.npy``: Document-level embeddings, shape ``(N_docs, D)``.
- ``cache/chunk_embeddings.npy``: Chunk-level embeddings, shape ``(N_chunks, D)``.
- ``cache/chunk_metadata.json``: Parallel metadata mapping each chunk row to its
  source movie ID and chunk position.
"""

from typing import Any

import numpy as np
import os
import json
import re
from sentence_transformers import SentenceTransformer
from lib.search_utils import CACHE_DIR, load_movies, CACHE_DIR


class SemanticSearch:
    """Document-level semantic search using dense embeddings and cosine similarity.

    Attributes:
        model (SentenceTransformer): Pretrained embedding model.
        embeddings (np.ndarray | None): Matrix of document vectors with shape
            ``(N_docs, D)`` once built or loaded.
        documents (list[dict[str, Any]] | None): Loaded movie records aligned by
            index with ``embeddings``.
        document_map (dict[Any, dict[str, Any]]): Lookup table mapping each
            movie's ``"id"`` to its full document dict.
    """

    def __init__(self, model: str = "all-MiniLM-L6-v2") -> None:
        """Initialize the semantic search engine with a sentence-transformer model.

        Args:
            model: Hugging Face / sentence-transformers model name or local path.
                Defaults to ``"all-MiniLM-L6-v2"`` (384-dimensional vectors).
        """
        self.model = SentenceTransformer(model)
        self.embeddings: np.ndarray | None = None
        self.documents: list[dict[str, Any]] | None = None
        self.document_map: dict[Any, dict[str, Any]] = {}

    def generate_embedding(self, text: str) -> np.ndarray:
        """Encode a single text string into a 1D embedding vector.

        Args:
            text: Non-empty input text to embed.

        Returns:
            1D NumPy array representing the text embedding (shape ``(D,)``).

        Raises:
            ValueError: If ``text`` is empty or contains only whitespace.
        """
        if len(text) == 0 or text.isspace():
            raise ValueError("Input text cannot be empty or whitespace.")
        return self.model.encode([text])[0]

    def build_embeddings(self, documents: list[dict[str, Any]]) -> np.ndarray:
        """Compute, cache, and store embeddings for a list of movie documents.

        Each document is formatted as ``"<title>: <description>"`` before encoding.
        Writes the resulting matrix to ``cache/movie_embeddings.npy`` (creating
        ``cache/`` if it does not exist).

        Args:
            documents: Movie dicts, each containing ``"id"``, ``"title"``, and
                ``"description"`` keys.

        Returns:
            2D NumPy array of document embeddings with shape ``(len(documents), D)``.
        """
        self.documents = documents
        doc_list = []
        for document in documents:
            self.document_map[document["id"]] = document
            doc_list.append(f"{document['title']}: {document['description']}")
        self.embeddings = self.model.encode(doc_list, show_progress_bar=True)

        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(os.path.join(CACHE_DIR, "movie_embeddings.npy"), self.embeddings)

        return self.embeddings

    def load_or_create_embeddings(self, documents: list[dict[str, Any]]) -> np.ndarray:
        """Load cached document embeddings if valid, otherwise rebuild them.

        Reuses ``cache/movie_embeddings.npy`` only when the file exists and its
        row count matches ``len(documents)``. Populates ``self.documents`` and
        ``self.document_map`` in all cases.

        Args:
            documents: Movie dicts, each containing ``"id"``, ``"title"``, and
                ``"description"`` keys.

        Returns:
            2D NumPy array of document embeddings with shape ``(len(documents), D)``.
        """
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document
        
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

    def search(self, query: str, limit: int) -> list[tuple[dict[str, Any], float]]:
        """Rank indexed documents by cosine similarity to a natural-language query.

        Args:
            query: Search query string.
            limit: Maximum number of top-scoring results to return.

        Returns:
            List of ``(document, similarity_score)`` tuples sorted in descending
            order of cosine similarity, truncated to ``limit``.

        Raises:
            ValueError: If embeddings have not been loaded or built yet, or if
                ``query`` is empty/whitespace.
        """
        if self.embeddings is None:
            raise ValueError("No embeddings loaded. Call `load_or_create_embeddings` first.")
    
        query_embedding = self.generate_embedding(query)
        similarities_store = []
    
        for idx, doc_embedding in enumerate(self.embeddings):
            similarities_store.append((self.documents[idx], cosine_similarity(query_embedding, doc_embedding)))
    
        # Sort by similarity (descending) and return top `limit` results
        similarities_store.sort(key=lambda x: x[1], reverse=True)
        return similarities_store[:limit]


class ChunkedSemanticSearch(SemanticSearch):
    """Chunk-level semantic search that embeds sentence windows per movie.

    Extends ``SemanticSearch`` by splitting each movie's description into
    overlapping sentence chunks so retrieval can match localized passages rather
    than averaging an entire movie into one vector.

    Invariant:
        ``self.chunk_embeddings[i]`` corresponds 1-to-1 with
        ``self.chunk_metadata[i]``.

    Attributes:
        chunk_embeddings (np.ndarray | None): Matrix of chunk vectors with shape
            ``(total_chunks, D)``.
        chunk_metadata (list[dict[str, Any]] | None): Parallel metadata list where
            each entry has ``{"movie_idx": <doc id>, "chunk_idx": int,
            "total_chunks": int}``.
    """

    def __init__(self, model_name: str = "all-MiniLM-L6-v2") -> None:
        """Initialize chunked semantic search with the shared embedding model.

        Args:
            model_name: Sentence-transformer model name or local path.
        """
        super().__init__(model_name)
        self.chunk_embeddings: np.ndarray | None = None
        self.chunk_metadata: list[dict[str, Any]] | None = None

    def build_chunk_embeddings(self, documents: list[dict[str, Any]]) -> np.ndarray:
        """Split movie descriptions into sentence chunks, embed them, and cache results.

        Uses ``semantic_chunk(..., max_chunk_size=4, overlap=1)`` on each
        document's ``"description"``, encodes all resulting chunks in one batch,
        and writes:
        - ``cache/chunk_embeddings.npy``: 2D float array of chunk embeddings.
        - ``cache/chunk_metadata.json``: JSON object ``{"chunks": [...],
          "total_chunks": N}``.

        Note:
            Creates ``CACHE_DIR`` if it does not exist. Each metadata entry's
            ``"movie_idx"`` stores ``document["id"]``.

        Args:
            documents: Movie dicts containing ``"id"`` and ``"description"`` keys.

        Returns:
            2D NumPy array of chunk embeddings with shape ``(total_chunks, D)``.
        """
        self.documents = documents
        self.document_map = {}
        all_chunks = []
        chunk_metadata = []
        for document in documents:
            if not document:
                continue
            self.document_map[document["id"]] = document
            doc_chunks = semantic_chunk(document["description"], max_chunk_size=4, overlap=1)
            for chunk in doc_chunks:
                all_chunks.append(chunk)

            for idx, chunk in enumerate(doc_chunks):
                chunk_metadata.append(
                    {
                        "movie_idx": document["id"],
                        "chunk_idx": idx,
                        "total_chunks": len(doc_chunks)
                    }
                )
        self.chunk_embeddings = self.model.encode(all_chunks, show_progress_bar=True)
        self.chunk_metadata = chunk_metadata

        os.makedirs(CACHE_DIR, exist_ok=True)
        np.save(os.path.join(CACHE_DIR, "chunk_embeddings.npy"), self.chunk_embeddings)

        with open(os.path.join(CACHE_DIR, "chunk_metadata.json"), "w") as f:
            json.dump({"chunks": chunk_metadata, "total_chunks": len(all_chunks)}, f, indent=2)

        return self.chunk_embeddings

    def load_or_create_chunk_embeddings(self, documents: list[dict[str, Any]]) -> np.ndarray:
        """Load cached chunk embeddings and metadata, or build them if missing.

        Populates ``self.documents`` and ``self.document_map`` (keyed by movie
        ``"id"``). Loads from ``cache/chunk_embeddings.npy`` and
        ``cache/chunk_metadata.json`` only when both files exist; otherwise
        delegates to ``build_chunk_embeddings``.

        Args:
            documents: Movie dicts containing ``"id"`` and ``"description"`` keys.

        Returns:
            2D NumPy array of chunk embeddings with shape ``(total_chunks, D)``.
        """
        self.documents = documents
        for document in documents:
            self.document_map[document["id"]] = document
            
        chunk_embeddings_path = os.path.join(CACHE_DIR, "chunk_embeddings.npy")
        chunk_metadata_path = os.path.join(CACHE_DIR, "chunk_metadata.json")
        if os.path.exists(chunk_embeddings_path) and os.path.exists(chunk_metadata_path):
            self.chunk_embeddings = np.load(chunk_embeddings_path)
            with open(chunk_metadata_path, "r") as f:
                metadata = json.load(f)
                self.chunk_metadata = metadata["chunks"]
            return self.chunk_embeddings

        
        print("No cached chunk embeddings found. Building new chunk embeddings.")
        return self.build_chunk_embeddings(documents)
    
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

        Raises:
            ValueError: If chunk embeddings have not been loaded or built yet, or if
                ``query`` is empty/whitespace.
        """
        if self.chunk_embeddings is None or self.chunk_metadata is None:
            raise ValueError("No chunk embeddings loaded. Call `load_or_create_chunk_embeddings` first.")
    
        query_embedding = self.generate_embedding(query)
        chunk_scores= []
    
        for idx, chunk_embedding in enumerate(self.chunk_embeddings):
            movie_idx= self.chunk_metadata[idx]["movie_idx"]
            chunk_idx = self.chunk_metadata[idx]["chunk_idx"]
            score = cosine_similarity(query_embedding, chunk_embedding)
            chunk_scores.append({
                "movie_idx": movie_idx,
                "chunk_idx": chunk_idx,
                "score": score
            })
    
        movie_scores = {}
        
        for chunk in chunk_scores:
            movie_idx = chunk["movie_idx"]
            score = chunk["score"]
            if movie_idx not in movie_scores or score > movie_scores[movie_idx]["score"]:
                movie_scores[movie_idx] = {
                    "chunk_idx": chunk["chunk_idx"],
                    "score": score
                }
        
        sorted_movies = sorted(movie_scores.items(), key=lambda x: x[1]["score"], reverse=True)
        top_results = sorted_movies[:limit] # (movie_idx, value)
        
        results = []
        for result in top_results:
            movie_idx = result[0]
            score = result[1]["score"]
            movie = self.document_map[movie_idx]
            results.append({
                "id": movie_idx,
                "title": movie["title"],
                "document": movie["description"][:100],
                "score": round(score, 3),
            })
        
        return results
        
        

def verify_model() -> None:
    """Instantiate ``SemanticSearch`` and print the loaded model and max token length."""
    semantic_search = SemanticSearch()
    
    print(f"Model loaded: {semantic_search.model}")
    print(f"Max sequence length: {semantic_search.model.max_seq_length}")


def embed_text(text: str) -> None:
    """Embed arbitrary text and print a preview of its vector and dimensionality.

    Args:
        text: Input string to embed.
    """
    semanticsearch = SemanticSearch()
    embedding = semanticsearch.generate_embedding(text)
    print(f"Text: {text}")
    print(f"First 3 dimensions: {embedding[:3]}")
    print(f"Dimensions: {embedding.shape[0]}")


def verify_embedding() -> None:
    """Load or build movie embeddings and print corpus count and matrix shape."""
    semanticsearch = SemanticSearch()
    
    movies = load_movies()
    semanticsearch.load_or_create_embeddings(movies)
    print(f"Number of docs: {len(semanticsearch.documents)}")
    print(f"Embedding shape: {semanticsearch.embeddings.shape[0]} vectors in {semanticsearch.embeddings.shape[1]} dimensions")


def embed_query(query: str) -> None:
    """Embed a search query and print a preview of its vector and shape.

    Args:
        query: Search query string to embed.
    """
    semanticsearch = SemanticSearch()
    query_embedding = semanticsearch.generate_embedding(query)
    print(f"Query: {query}")
    print(f"First 3 dimensions: {query_embedding[:3]}")
    print(f"Shape: {query_embedding.shape}")


def cosine_similarity(vec1: np.ndarray, vec2: np.ndarray) -> float:
    """Compute cosine similarity between two 1D vectors.

    Args:
        vec1: First embedding vector.
        vec2: Second embedding vector of the same length.

    Returns:
        Cosine similarity in ``[-1.0, 1.0]``, or ``0.0`` if either vector has
        zero magnitude.
    """
    dot_product = np.dot(vec1, vec2)
    norm1 = np.linalg.norm(vec1)
    norm2 = np.linalg.norm(vec2)
    
    if norm1 == 0 or norm2 == 0:
        return 0.0
    
    return dot_product / (norm1 * norm2)


def search_command(query: str, limit: int) -> list[tuple[dict[str, Any], float]]:
    """Run document-level semantic search against the movie corpus.

    Args:
        query: Natural-language search query.
        limit: Maximum number of results to return.

    Returns:
        List of ``(movie_dict, similarity_score)`` tuples sorted descending.
    """
    semanticsearch = SemanticSearch()
    movies = load_movies()
    semanticsearch.load_or_create_embeddings(movies)
    return semanticsearch.search(query, limit)


def chunking_command(text: str, chunk_size: int, overlap: int) -> list[str]:
    """Split text into fixed-size word chunks with optional word overlap.

    Args:
        text: Input text to split on whitespace.
        chunk_size: Maximum number of words per chunk.
        overlap: Number of trailing words shared between consecutive chunks.

    Returns:
        List of word-joined chunk strings (empty list if ``text`` has no words).
    """
    splitted_text = text.split()
    if not splitted_text:
        return []
    if len(splitted_text) <= chunk_size:
        return [" ".join(splitted_text)]
    
    # For loop approach with overlap
    # for i in range(0, len(splitted_text), chunk_size - overlap):
    #     chunk = splitted_text[i:i+chunk_size]
    #     chunks.append(" ".join(chunk))
        #   if i+chunk_size >= len(splitted_text):
        #       break
    # return chunks
    
    # while loop approach with overlap : works better for small texts and edge cases
    start = 0
    chunks = []
    step = chunk_size - overlap if overlap > 0 else chunk_size
    
    while start < len(splitted_text):
        end = start + chunk_size
        chunk = splitted_text[start:end]
        chunks.append(" ".join(chunk))
        if end >= len(splitted_text):
            break
        start += step
    return chunks


def semantic_chunk(text: str, max_chunk_size: int, overlap: int) -> list[str]:
    """Split text into sentence-boundary chunks using a sliding window.

    Splits on whitespace following ``.``, ``!``, or ``?`` punctuation and groups
    up to ``max_chunk_size`` sentences per chunk, advancing by
    ``max_chunk_size - overlap`` when ``overlap > 0``.

    Args:
        text: Input text to chunk into sentences.
        max_chunk_size: Maximum number of sentences per chunk.
        overlap: Number of overlapping sentences between consecutive chunks.

    Returns:
        List of chunk strings joined by single spaces.

    Raises:
        ValueError: If ``max_chunk_size <= 0``, ``overlap < 0``, or
            ``overlap >= max_chunk_size``.
    """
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


def embed_chunks() -> ChunkedSemanticSearch:
    """Load movies and build or load their chunk-level embeddings.

    Returns:
        A ``ChunkedSemanticSearch`` instance populated with ``chunk_embeddings``,
        ``chunk_metadata``, ``documents``, and ``document_map``.
    """
    movies = load_movies()
    chunk_semantic_search = ChunkedSemanticSearch()
    chunk_semantic_search.load_or_create_chunk_embeddings(movies)
    return chunk_semantic_search

