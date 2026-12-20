import argparse
from semantic_search import embed_query, verify_embedding, verify_model, embed_text, search_command, chunking_command, semantic_chunk, embed_chunks, ChunkedSemanticSearch
from lib.search_utils import load_movies

def main():
    parser = argparse.ArgumentParser(description="Semantic Search CLI")
    subparsers = parser.add_subparsers(dest="command", help="Available commands")
    
    # Add subparsers for each command - verify model
    subparsers.add_parser("verify", help="Get term frequency for a document and term")
    
    # Add subparser for embedding in chunks
    embed_chunk_parser = subparsers.add_parser("embed-chunks", help="Generate embeddings for document chunks")
    
    # Add subparser for embedding text
    embed_text_parser = subparsers.add_parser("embed_text", help="Generate embedding for a given text")
    embed_text_parser.add_argument("text", type=str, help="Text to generate embedding for")
    
    # Add subparser for verifying embeddings
    subparsers.add_parser("verify_embeddings", help="Verify if our embeddings are correct")
    
    
    # Add subparser for embedding a query
    embed_query_parser = subparsers.add_parser("embed_query", help="Generate embedding for a query")
    embed_query_parser.add_argument("query", type=str, help="Query to generate embedding for")
    
    # Add subparser for searching
    search_parser = subparsers.add_parser("search", help="Search movies using semantic search")
    search_parser.add_argument("query", type=str, help="Search query")
    search_parser.add_argument("--limit", type=int, nargs="?", default=5, help="Maximum number of results to return")
    
    # Add subparser for chunking
    chunking_parser = subparsers.add_parser("chunk", help="Test chunking of documents")
    chunking_parser.add_argument("text", type=str, help="Text to chunk")
    chunking_parser.add_argument("--chunk-size", type=int, nargs="?", default=200, help="Size of each chunk")
    chunking_parser.add_argument("--overlap", type=int, nargs="?", default=20, help="Overlap between chunks")
    
    
    # Add subparser for semantic chunking
    semantic_chunk_parser = subparsers.add_parser("semantic-chunk", help="Test semantic chunking of documents")
    semantic_chunk_parser.add_argument("text", type=str, help="Text to chunk")
    semantic_chunk_parser.add_argument("--max-chunk-size", type=int, nargs="?", default=4, help="Size of each chunk")
    semantic_chunk_parser.add_argument("--overlap", type=int, nargs="?", default=0, help="Overlap between chunks")
    
    # Add subparser for searching chunks
    search_chunks_parser = subparsers.add_parser("search-chunked", help="Search movies using semantic search on chunked embeddings")
    search_chunks_parser.add_argument("query", type=str, help="Search query")
    search_chunks_parser.add_argument("--limit", type=int, nargs="?", default=5, help="Maximum number of results to return")

    args = parser.parse_args()

    match args.command:
        case "verify":
            verify_model()
        case "embed_text":
            embed_text(args.text)
        case "verify_embeddings":
            verify_embedding()
        case "embed_query":
            embed_query(args.query)
        case "search":
            result = search_command(args.query, args.limit)\
            
            count = 1
            for doc, score in result:
                print(f"{count}. {doc['title']} (Similarity: {score:.4f})\n {doc['description']}\n")
                count += 1
        case "chunk":
            chunks = chunking_command(args.text, args.chunk_size, args.overlap)
            print(f"Chunking {len(args.text)} characters")
            for idx, chunk in enumerate(chunks, start=1):
                print(f"{idx}. {chunk}\n")
        case "semantic-chunk":
            chunks = semantic_chunk(args.text, args.max_chunk_size, args.overlap)
            print(f"Semantically chunking {len(args.text)} characters")
            for idx, chunk in enumerate(chunks, start=1):
                print(f"{idx}. {chunk}\n") 
        case "embed-chunks":
            chunk_embedding_obj = embed_chunks()
            print(f"Generated {len(chunk_embedding_obj.chunk_embeddings)} chunked embeddings")
        case "search-chunked":
            movies = load_movies()
            chunk = ChunkedSemanticSearch()
            chunk.load_or_create_chunk_embeddings(movies)
            result = chunk.search_chunks(args.query, args.limit)
            for idx, content in enumerate(result, start=1):
                print(f"\n{idx}. {content['title']} (score: {content['score']:.4f})")
                print(f"   {content['document']}...")
        case _:
            parser.print_help()

if __name__ == "__main__":
    main()
