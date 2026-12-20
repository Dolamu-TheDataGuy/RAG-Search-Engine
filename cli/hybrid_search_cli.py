import argparse
from hybrid_search import HybridSearch, normalize_scores
from lib.search_utils import load_movies

def main() -> None:
    parser = argparse.ArgumentParser(description="Hybrid Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    normalizer_parser = subparsers.add_parser("normalize", help="normalize a query using the hybrid search model")
    normalizer_parser.add_argument("scores", nargs='*', type=float, help="Query to normalize")
    
    weighted_search_parser = subparsers.add_parser("weighted-search", help="Perform weighted hybrid search")
    weighted_search_parser.add_argument("query", type=str, help="Search query")
    weighted_search_parser.add_argument("--alpha", type=float, default=0.5, help="BM25 keyword search weight (between 0 and 1)")
    weighted_search_parser.add_argument("--limit", type=int, default=5, help="Maximum number of results to return")
    
    

    args = parser.parse_args()

    match args.command:
        case "normalize":
            normalized_scores = normalize_scores(args.scores)
            for score in normalized_scores:
                print(f"{score:.4f}")
        case "weighted-search":
            movies = load_movies()
            hybrid_search = HybridSearch(documents=movies)
            results = hybrid_search.weighted_search(args.query, args.alpha, args.limit)
            for i, res in enumerate(results, start=1):
                print(f"{i}. {res['title']}\n Hybrid Score: {res['hybrid_score']:.3f}\n BM25: {res['bm25_score']:.3f} Semantic: {res['semantic_score']:.3f}\n {res['document']}...")

        case _:
            parser.print_help()
        

if __name__ == "__main__":
    main()
