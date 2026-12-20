import os

from lib.keyword_search import InvertedIndex
from semantic_search import ChunkedSemanticSearch


class HybridSearch:
    def __init__(self, documents: list[dict]) -> None:
        self.documents = documents
        self.semantic_search = ChunkedSemanticSearch()
        self.semantic_search.load_or_create_chunk_embeddings(documents)

        self.idx = InvertedIndex()
        if not os.path.exists(self.idx.index_path):
            self.idx.build()
            self.idx.save()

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

        combined = {}

        for result, norm_score in zip(semantic_results, normalized_semantic_scores):
            doc_id = result["id"]
            combined[doc_id] = {
                "title": result["title"],
                "document": result["document"],
                "bm25_score": 0.0,
                "semantic_score": norm_score,
            }

        for result, norm_score in zip(bm25_results, normalized_bm25_scores):
            doc_id = result[0]
            if doc_id in combined:
                combined[doc_id]["bm25_score"] = norm_score
            else:
                combined[doc_id] = {
                    "title": result[1]["title"],
                    "document": result[1]["description"][:100],
                    "bm25_score": norm_score,
                    "semantic_score": 0.0,
                }

        for doc_id, content in combined.items():
            content["id"] = doc_id
            content["hybrid_score"] = hybrid_score(content["bm25_score"], content["semantic_score"], alpha)

        sorted_results = sorted(combined.values(), key=lambda x: x["hybrid_score"], reverse=True)
        return sorted_results[:limit]

    def rrf_search(self, query: str, k: int, limit: int = 10) -> list[dict]:
        raise NotImplementedError("RRF hybrid search is not implemented yet.")


def normalize_scores(scores: list[float]) -> list[float]:
    if len(scores) == 0:
        return []

    min_score = min(scores)
    max_score = max(scores)

    if min_score == max_score:
        return [1.0] * len(scores)
    else:
        return [(score - min_score) / (max_score - min_score) for score in scores]


def hybrid_score(bm25_score: float, semantic_score: float, alpha: float = 0.5) -> float:
    return alpha * bm25_score + (1 - alpha) * semantic_score
