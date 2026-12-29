import json
import os
import re
import time

from dotenv import load_dotenv
from openai import OpenAI
from openai.types.chat import ChatCompletionMessageParam

from lib.keyword_search import InvertedIndex
from semantic_search import ChunkedSemanticSearch
from sentence_transformers import CrossEncoder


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
                "document": doc["description"],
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


def rrf_score(rank: int, k: int = 60) -> float:
    return 1 / (k + rank)


def enhance_query(query: str, method: str) -> str | None:
    if method == "spell":
        prompt = f"""Fix any spelling errors in the user-provided movie search query below.
        Correct only clear, high-confidence typos. Do not rewrite, add, remove, or reorder words.
        Preserve punctuation and capitalization unless a change is required for a typo fix.
        If there are no spelling errors, or if you're unsure, output the original query unchanged.
        Output only the final query text, nothing else.
        User query: "{query}"
        """
    elif method == "rewrite":
        prompt = f"""Rewrite the user-provided movie search query below to be more specific and searchable.

        Consider:
        - Common movie knowledge (famous actors, popular films)
        - Genre conventions (horror = scary, animation = cartoon)
        - Keep the rewritten query concise (under 10 words)
        - It should be a Google-style search query, specific enough to yield relevant results
        - Don't use boolean logic

        Examples:
        - "that bear movie where leo gets attacked" -> "The Revenant Leonardo DiCaprio bear attack"
        - "movie about bear in london with marmalade" -> "Paddington London marmalade"
        - "scary movie with bear from few years ago" -> "bear horror movie 2015-2020"

        If you cannot improve the query, output the original unchanged.
        Output only the rewritten query text, nothing else.

        User query: "{query}"
        """
    elif method == "expand":
        prompt = f"""Expand the user-provided movie search query below with related terms.

        Add synonyms and related concepts that might appear in movie descriptions.
        Keep expansions relevant and focused.
        Output only the additional terms; they will be appended to the original query.

        Examples:
        - "scary bear movie" -> "scary horror grizzly bear movie terrifying film"
        - "action movie with bear" -> "action thriller bear chase fight adventure"
        - "comedy with bear" -> "comedy funny bear humor lighthearted"

        User query: "{query}"
    """
    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")

    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")
    messages: list[ChatCompletionMessageParam] = [
        {
            "role": "user",
            "content": prompt,
        }
    ]

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    responses = client.chat.completions.create(
        model="openrouter/free",
        messages=messages,
        )

    return responses.choices[0].message.content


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


def rerank_results(query:str, results: list[dict], rerank_method: str, limit: int) -> list[dict]:
    if rerank_method == "cross_encoder":
        if not results:
            return []
        pair = [[query, f"{doc.get('title', '')} - {doc.get('document', '')}"] for doc in results]
        cross_encoder = CrossEncoder("cross-encoder/ms-marco-TinyBERT-L2-v2")
        scores = cross_encoder.predict(pair)
        for result in result:
            result['cross_encoder_score'] = scores[results.index(result)]
        sorted_results = sorted(results, key=lambda x: x['cross_encoder_score'], reverse=True)
        return sorted_results[:limit]
            
        

    load_dotenv()
    api_key = os.getenv("OPENROUTER_API_KEY")
    if not api_key:
        raise RuntimeError("OPENROUTER_API_KEY environment variable not set")

    client = OpenAI(
        base_url="https://openrouter.ai/api/v1",
        api_key=api_key,
    )

    if rerank_method == "individual":
        for result in results:
            prompt = f"""Rate how well this movie matches the search query.

            Query: "{query}"
            Movie: {result.get("title", "")} - {result.get("document", "")}

            Consider:
            - Direct relevance to query
            - User intent (what they're looking for)
            - Content appropriateness

            Rate 0-10 (10 = perfect match).
            Output ONLY the number in your response, no other text or explanation.

            Score:"""

            messages: list[ChatCompletionMessageParam] = [
                {
                    "role": "user",
                    "content": prompt,
                }
            ]

            responses = client.chat.completions.create(
                model="openrouter/free",
                messages=messages,
            )

            raw_score = (responses.choices[0].message.content or "").strip()
            match = re.search(r"\d+(?:\.\d+)?", raw_score)
            result["rerank_score"] = float(match.group() if match else 0.0)

            time.sleep(3) # to avoid OpenRouter free-tier rate limits

        reranked_results = sorted(results, key=lambda x: x['rerank_score'], reverse=True)
    elif rerank_method == "batch":
        doc_map = {doc['id']: doc for doc in results}
        doc_list_str = "\n".join(
            f"-  ID: {doc['id']}  | Title: {doc['title']}  | Description: {doc['document']}"
            for doc in results
        )

        prompt = f"""Rank the movies listed below by relevance to the following search query.

        Query: "{query}"

        Movies:
        {doc_list_str}

        Return the movie IDs in order of relevance, best match first.

        Your response must be a raw JSON array of integers.
        Do not wrap the JSON in Markdown. Do not use a ```json code block.
        Do not include any explanatory text.

        For example:
        [75, 12, 34, 2, 1]

        Ranking:"""

        messages = [{
            "role": "user",
            "content": prompt,
        }]

        responses = client.chat.completions.create(
            model="openrouter/free",
            messages=messages,
        )

        raw_response = (responses.choices[0].message.content or "").strip()
        ranked_ids = _parse_ranked_ids(raw_response)

        reranked_results = []
        seen = set()
        for doc_id in ranked_ids:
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
    else:
        raise ValueError(f"Unsupported rerank method: {rerank_method}")
    return reranked_results[:limit]
