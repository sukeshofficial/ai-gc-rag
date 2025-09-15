'''
Goal: Read uploaded files (e.g., JSON or text), split into semantic chunks, and store chunk text + metadata.
Key Decisions:
* Use semantic chunking: Group JSON entries (e.g., Q&A pairs), split TXT on paragraphs.
* Output: List of dicts, e.g., [{"text": "chunk content", "metadata": {"file": "filename", "chunk_id": 0}}].
* Handle JSON vs. TXT: Parse JSON for Jeopardy structure; read TXT as raw text.
'''

import json
import os
import re
from typing import List, Dict

def clean_text(text: str) -> str:
    """Basic cleaning: Strip JSON artifacts, normalize whitespace."""
    clean = re.sub(r'[\'\"{}\[\],\\]', ' ', text)
    clean = re.sub(r'\s+', ' ', clean).strip()
    return clean

def ingest_and_chunk_single(file_path: str) -> List[Dict[str, any]]:
    """Reads a single file (JSON or TXT), chunks semantically, adds metadata."""
    if not os.path.exists(file_path):
        raise ValueError(f"File not found: {file_path}")
    
    chunks = []
    file_name = os.path.basename(file_path)
    
    with open(file_path, 'r', encoding='utf-8') as f:
        if file_path.endswith('.json'):
            data = json.load(f)
            # Assume Jeopardy JSON is an array of {question, answer, category} objects
            if isinstance(data, list):
                for idx, entry in enumerate(data):
                    if isinstance(entry, dict) and all(k in entry for k in ('question', 'answer')):
                        text = f"Question: {clean_text(entry['question'])} Answer: {clean_text(entry['answer'])}"
                        if len(text) > 50:
                            chunks.append({"text": text, "metadata": {"file": file_name, "chunk_id": idx}})
                    else:
                        text = clean_text(json.dumps(entry, ensure_ascii=False))
                        if len(text) > 50:
                            chunks.append({"text": text, "metadata": {"file": file_name, "chunk_id": idx}})
            else:
                text = clean_text(json.dumps(data, ensure_ascii=False))
                if len(text) > 50:
                    chunks.append({"text": text, "metadata": {"file": file_name, "chunk_id": 0}})
        else:  # TXT
            text_content = f.read()
            raw_chunks = [chunk.strip() for chunk in text_content.split('\n\n') if len(clean_text(chunk.strip())) > 50]
            for idx, chunk_text in enumerate(raw_chunks):
                cleaned_chunk = clean_text(chunk_text)
                chunks.append({"text": cleaned_chunk, "metadata": {"file": file_name, "chunk_id": idx}})
    
    return chunks

def batch_ingest_and_chunk(data_dir: str = "../final_train_sample") -> List[Dict[str, any]]:
    """Scans data_dir for .json/.txt files, ingests, chunks, aggregates all chunks."""
    if not os.path.exists(data_dir):
        raise ValueError(f"Directory not found: {data_dir}")
    
    file_names = [f for f in os.listdir(data_dir) if f.endswith(('.json', '.txt'))]
    file_names.sort()
    file_paths = [os.path.join(data_dir, f) for f in file_names]
    
    if not file_paths:
        raise ValueError(f"No .json or .txt files found in {data_dir}")
    
    all_chunks = []
    print(f"Auto-discovered {len(file_paths)} files in {data_dir}: {', '.join(file_names)}")
    
    for file_path in file_paths:
        try:
            print(f"Processing {os.path.basename(file_path)}...")
            file_chunks = ingest_and_chunk_single(file_path)
            all_chunks.extend(file_chunks)
            print(f"  Added {len(file_chunks)} chunks from {os.path.basename(file_path)}")
        except Exception as e:
            print(f"Error processing {file_path}: {e}")
            continue
    
    print(f"\nTotal chunks generated: {len(all_chunks)} across {len(file_paths)} files")
    return all_chunks