"""
Step 5: Response Generation
Goal: Use retrieved chunks to generate a context-aware answer with citations.
Key Decisions:
* Prompt: Combine query + chunks, cite with [File: <file>, Chunk: <id>].
* Output: Dict with answer and citations.
* Model: Use OpenRouter's free Mistral model.
"""

import json
import requests
import os
from dotenv import load_dotenv
from typing import List, Dict

load_dotenv()

def generate_response(query: str, retrieved_chunks: List[Dict[str, any]]) -> Dict[str, any]:
    """Generates answer using OpenRouter's free model."""
    if not retrieved_chunks:
        return {"answer": "No relevant information found.", "citations": []}

    context = ""
    for i, chunk in enumerate(retrieved_chunks):
        context += f"Chunk {i+1} (File: {chunk['metadata']['file']}, Chunk ID: {chunk['metadata']['chunk_id']}):\n{chunk['text']}\n\n"

    prompt = f"""
        Answer the query '{query}' using only the following context. Be concise and accurate. Include citations with file name and chunk_id in the format: [File: <file>, Chunk: <id>].

        Context:
        {context}
    """

    OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY")
    if not OPENROUTER_API_KEY:
        raise ValueError("OPENROUTER_API_KEY not found in .env")

    api_url = "https://openrouter.ai/api/v1/chat/completions"
    headers = {"Authorization": f"Bearer {OPENROUTER_API_KEY}", "Content-Type": "application/json"}
    payload = {
        "model": "mistralai/mixtral-8x7b-instruct:free",
        "messages": [{"role": "system", "content": "You are a helpful Q&A assistant."}, {"role": "user", "content": prompt}],
        "max_tokens": 200,
        "temperature": 0.7
    }

    response = requests.post(api_url, headers=headers, json=payload).json()
    answer = response["choices"][0]["message"]["content"]

    citations = [f"[File: {chunk['metadata']['file']}, Chunk: {chunk['metadata']['chunk_id']}]" for chunk in retrieved_chunks if f"[File: {chunk['metadata']['file']}" in answer]
    return {"answer": answer.split("[File")[0].strip(), "citations": citations}