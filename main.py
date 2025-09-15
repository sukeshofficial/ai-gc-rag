from ingestion_chunking import batch_ingest_and_chunk
from metadata_indexing import build_metadata_index
from file_selection import user_file_selection
from query_processing import query_retrieval, init_pinecone_index, upsert_chunks_to_pinecone
from response import generate_response
import os
from dotenv import load_dotenv
import time
from sentence_transformers import SentenceTransformer
import pinecone
import json

load_dotenv()

def main():
    try:
        # Initialize global model
        print("Initializing model...")
        start_time = time.time()
        model = SentenceTransformer('all-MiniLM-L6-v2')
        print(f"Model initialized in {time.time() - start_time:.2f}s")

        # Initialize Pinecone
        api_key = os.getenv("PINECONE_API_KEY")
        if not api_key:
            raise ValueError("PINECONE_API_KEY not found in .env")
        index_name = "rag-index"
        index = init_pinecone_index(api_key, index_name)
        
        # Check if index is populated
        vector_count = index.describe_index_stats().total_vector_count
        all_chunks = []
        if vector_count == 0:
            print("Index is empty, performing initial ingestion and upsert...")
            # Step 1: Batch ingest all files from dir
            print("Starting ingestion...")
            start_time = time.time()
            all_chunks = batch_ingest_and_chunk("../final_train_sample")
            print(f"Generated {len(all_chunks)} chunks from {all_chunks[0]['metadata']['file'] if all_chunks else 'no file'} in {time.time() - start_time:.2f}s")

            # Summary print
            files_summary = {}
            for chunk in all_chunks:
                files_summary[chunk['metadata']['file']] = files_summary.get(chunk['metadata']['file'], 0) + 1
            print("\nPer-file summary:")
            for file, count in files_summary.items():
                print(f"  {file}: {count} chunks")
            if all_chunks:
                print(f"\nSample chunk from {all_chunks[0]['metadata']['file']}: {all_chunks[0]['text'][:200]}...")

            # Cache all_chunks
            with open("all_chunks.json", "w", encoding="utf-8") as f:
                json.dump(all_chunks, f, indent=2)

            # New: Upsert all chunks to Pinecone
            print("Starting Pinecone upsert...")
            start_time = time.time()
            upsert_chunks_to_pinecone(all_chunks, index, model)
            print(f"Upserted {len(all_chunks)} chunks to Pinecone index '{index_name}' in {time.time() - start_time:.2f}s")

            # Step 2: Build metadata index
            print("Building metadata index...")
            start_time = time.time()
            metadata = build_metadata_index(all_chunks)
            print(f"Metadata built in {time.time() - start_time:.2f}s: {metadata}")
        else:
            print(f"Index '{index_name}' contains {vector_count} vectors, skipping ingestion and upsert.")
            # Load cached all_chunks
            if os.path.exists("all_chunks.json"):
                with open("all_chunks.json", "r", encoding="utf-8") as f:
                    all_chunks = json.load(f)
                print(f"Loaded {len(all_chunks)} chunks from cache, chunk_map size: {len({f'{c['metadata']['file']}_{c['metadata']['chunk_id']}': c for c in all_chunks})}")
            else:
                print("Warning: all_chunks.json not found. Please run with empty index first to generate cache.")
                raise FileNotFoundError("all_chunks.json is required for retrieval-only mode. Run with empty index to generate it.")

        # Step 3: User file selection
        print("Prompting for file selection...")
        start_time = time.time()
        selected_files = user_file_selection()
        print(f"Proceeding with {len(selected_files)} files in {time.time() - start_time:.2f}s")

        # Step 4: Query input and retrieval
        print("Waiting for query input...")
        start_time = time.time()
        query = input("Enter your query: ")
        retrieved_chunks = query_retrieval(query, all_chunks, selected_files, model_instance=model)
        print(f"Pinecone response matches: {len(retrieved_chunks)}")
        print(f"Retrieved {len(retrieved_chunks)} chunks in {time.time() - start_time:.2f}s:")
        for r in retrieved_chunks:
            print(f"Score: {r['score']:.2f} | File: {r['metadata']['file']} | Text: {r['text'][:100]}...")

        # Step 5: Generate response
        print("Generating response...")
        start_time = time.time()
        response = generate_response(query, retrieved_chunks)
        print(f"Response generated in {time.time() - start_time:.2f}s:\n\nAnswer: {response['answer']}\nCitations: {response['citations']}")
    except Exception as e:
        print(f"Error in main: {e}")

if __name__ == "__main__":
    main()