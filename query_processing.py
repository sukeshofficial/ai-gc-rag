"""
Step 4: Query Processing
Goal: Take a user query, vectorize it, and perform semantic retrieval only from chunks in selected files.
Key Decisions:
* Vectorization: Use SentenceTransformers (all-MiniLM-L6-v2) with global model for speed.
* Filtering: Filter by selected_files metadata.
* Retrieval: Query Pinecone for top-k with threshold.
* Output: List of dicts with text, metadata, score.
* Params: top_k=5, threshold=0.0.
"""

from typing import List, Dict, Optional
from sentence_transformers import SentenceTransformer
import pinecone
from pinecone import ServerlessSpec
import os
import numpy as np

# Global model instance (optional, passed if provided)
model = None

def init_pinecone_index(api_key: str, index_name: str = "rag-index"):
    """Initializes Pinecone index using v4 API."""
    pc = pinecone.Pinecone(api_key=api_key)
    existing_indexes = pc.list_indexes().names()
    if index_name not in existing_indexes:
        pc.create_index(
            name=index_name,
            dimension=384,
            metric="cosine",
            spec=ServerlessSpec(cloud="aws", region="us-east-1")
        )
    return pc.Index(index_name)

def upsert_chunks_to_pinecone(chunks: List[Dict[str, any]], index, model_instance: Optional[SentenceTransformer] = None) -> None:
    """Embeds chunks and upserts to Pinecone in batches."""
    global model
    used_model = model_instance if model_instance else model
    if not used_model:
        used_model = SentenceTransformer('all-MiniLM-L6-v2')
        if not model_instance:
            model = used_model  # Set global if no instance passed
    
    print(f"Preparing to upsert {len(chunks)} vectors...")
    texts = [c["text"] for c in chunks]
    embeddings = used_model.encode(texts, convert_to_numpy=True).astype(np.float32)
    vectors = [
        {
            "id": f"{c['metadata']['file']}_{c['metadata']['chunk_id']}",
            "values": emb.tolist(),
            "metadata": {
                "file": c["metadata"]["file"],
                "chunk_id": c["metadata"]["chunk_id"]
            }
        }
        for c, emb in zip(chunks, embeddings)
    ]
    
    batch_size = 100  # Increased to reduce API calls
    for i in range(0, len(vectors), batch_size):
        batch = vectors[i:i + batch_size]
        print(f"Upserting batch {i//batch_size + 1} of {len(vectors)//batch_size + 1} ({len(batch)} vectors)...")
        index.upsert(vectors=batch)
    print(f"Upsert completed for {len(chunks)} vectors.")

def query_retrieval(query: str, all_chunks: List[Dict[str, any]], selected_files: List[str], top_k: int = 5, threshold: float = 0.0, model_instance: Optional[SentenceTransformer] = None) -> List[Dict[str, any]]:
    """Vectorize query, filter by selected_files, retrieve top-k from Pinecone."""
    filtered_chunks = [c for c in all_chunks if c["metadata"]["file"] in selected_files]
    if not filtered_chunks:
        print("Retrieved 0 chunks.")
        return []
    
    api_key = os.getenv("PINECONE_API_KEY")
    index = init_pinecone_index(api_key)
    
    # Embed query
    global model
    used_model = model_instance if model_instance else model
    if not used_model:
        used_model = SentenceTransformer('all-MiniLM-L6-v2')
        if not model_instance:
            model = used_model
    query_vec = used_model.encode([query], convert_to_numpy=True).astype(np.float32)[0]
    
    # Query Pinecone
    filter_condition = {"file": {"$in": selected_files}}
    result = index.query(
        vector=query_vec.tolist(),
        top_k=top_k,
        include_metadata=True,
        filter=filter_condition
    )
    print(f"Pinecone query returned {len(result['matches'])} matches with scores: {[m['score'] for m in result['matches']]}")
    
    top_chunks = []
    chunk_map = {f"{c['metadata']['file']}_{c['metadata']['chunk_id']}": c for c in all_chunks}
    for match in result["matches"]:
        score = match["score"]
        if score >= threshold:
            metadata = match["metadata"]
            chunk_id = f"{metadata['file']}_{metadata['chunk_id']}"
            if chunk_id in chunk_map:
                full_chunk = chunk_map[chunk_id]
                top_chunks.append({
                    "text": full_chunk["text"],
                    "metadata": {"file": metadata["file"], "chunk_id": metadata["chunk_id"]},
                    "score": float(score)
                })
    
    top_chunks.sort(key=lambda x: x["score"], reverse=True)
    print(f"Retrieved {len(top_chunks)} chunks:")
    for chunk in top_chunks:
        print(f"Score: {chunk['score']:.2f} | File: {chunk['metadata']['file']} | Text: {chunk['text']}...")
    
    return top_chunks