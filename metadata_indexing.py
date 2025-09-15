import json
from typing import List, Dict
from collections import defaultdict

def build_metadata_index(all_chunks: List[Dict[str, any]]) -> Dict[str, any]:
    """
    Aggregates metadata for all chunks into a file index, saved to chunks_metadata.json.
    Returns a dict with file stats and total chunks.
    """
    file_stats = defaultdict(lambda: {"chunk_count": 0, "total_chars": 0})
    
    for chunk in all_chunks:
        file_name = chunk["metadata"]["file"]
        file_stats[file_name]["chunk_count"] += 1
        file_stats[file_name]["total_chars"] += len(chunk["text"])
    
    metadata = {
        "files": [
            {
                "name": file_name,
                "chunk_count": stats["chunk_count"],
                "total_chars": stats["total_chars"]
            }
            for file_name, stats in file_stats.items()
        ],
        "total_chunks": sum(stats["chunk_count"] for stats in file_stats.values())
    }
    
    with open("chunks_metadata.json", "w", encoding="utf-8") as f:
        json.dump(metadata, f, indent=2)
    
    return metadata