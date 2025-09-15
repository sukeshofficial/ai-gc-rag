import json
from typing import List

def user_file_selection(metadata_file: str = "chunks_metadata.json") -> List[str]:
    """
    Loads metadata, displays available files, gets user selection.
    Returns list of selected file names from metadata.
    """
    with open(metadata_file, 'r', encoding='utf-8') as f:
        metadata = json.load(f)

    files = {f["name"].lower(): f["name"] for f in metadata["files"]}
    print("Available files:")
    for file_info in metadata["files"]:
        print(f"- {file_info['name']} ({file_info['chunk_count']} chunks, {file_info['total_chars']} chars)")

    user_input = input("\nWhich files to include? (comma-separated names, or 'all'): ").strip().lower()

    if user_input == 'all':
        selected = [f["name"] for f in metadata["files"]]
    else:
        selected_names = [name.strip() for name in user_input.split(',')]
        selected = [files.get(name.lower(), name) for name in selected_names if name.lower() in files]
        invalid = [name for name in selected_names if name.lower() not in files]
        if invalid:
            print(f"Warning: Ignored invalid files: {', '.join(invalid)}")

    print(f"Selected: {selected}")
    return selected