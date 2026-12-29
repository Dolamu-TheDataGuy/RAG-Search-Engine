import argparse
from hybrid_search import HybridSearch, normalize_scores, enhance_query, rerank_results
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
    
    rrf_search_parser = subparsers.add_parser("rrf-search", help='Perform RRF hybrid search')
    rrf_search_parser.add_argument("query", type=str, help="Search query")
    rrf_search_parser.add_argument("--k", type=int, default=60, help="parameter that controls the influence of the rank in the RRF score")
    rrf_search_parser.add_argument("--limit", type=int, default=10, help="Maximum number of results to return")
    rrf_search_parser.add_argument("--enhance", type=str, choices=["spell", "rewrite", "expand"], help="Query enhancement method")
    rrf_search_parser.add_argument("--rerank-method", type=str, choices=['batch', 'individual', 'cross_encoder'], help="Reranking method")
    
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
        case "rrf-search":
            movies = load_movies()
            hybrid_search = HybridSearch(documents=movies)
            query = args.query
            if args.enhance:
                enhanced_query = enhance_query(args.query, args.enhance)
                if enhanced_query:
                    query = enhanced_query
                    print(f"Enhanced query ({args.enhance}):  '{args.query}' -> '{enhanced_query}")
                else:
                    print(f"Query enhancement ({args.enhance}) failed. Using original query: '{args.query}'")
            fetch_limit = args.limit * 5 if args.rerank_method else args.limit
            results = hybrid_search.rrf_search(query, args.k, fetch_limit)
            
            if args.rerank_method:
                print(f"Reranking top {args.limit} results using {args.rerank_method} method...\n")
                results = rerank_results(query, results, args.rerank_method, args.limit)
            for i, res in enumerate(results, start=1):
                print(f"{i}.  {res['title']}")
                if args.rerank_method == 'individual':
                    print(f"  Reranked Score: {res['rerank_score']:.3f}/10")
                elif args.rerank_method == 'cross_encoder':
                    print(f"    Cross Encoder Score: {res['cross_encoder_score']:.3f}")
                elif args.rerank_method == 'batch':
                    print(f"  Rerank Rank: {res['rerank_rank']}")
                print(f"   RRF Score: {res['rrf_score']:.3f}")
                print(f"   BM25 Rank: {res['bm25_rank']}, Semantic Rank: {res['semantic_rank']}")
                print(f"   {res['document'][:100]}...\n")
        case _:
            parser.print_help()
        

if __name__ == "__main__":
    main()
