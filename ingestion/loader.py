
from pathlib import Path
from typing import List, Tuple

def read_text_files(root: Path) -> List[Tuple[str, str]]:
    """
    Returns list of (doc_id, text) from .txt/.md files.
    """
    docs = []
    for ext in ("*.txt", "*.md"):
        for p in root.rglob(ext):
            try:
                text = p.read_text(encoding="utf-8", errors="ignore")
                docs.append((str(p), text))
            except Exception as e:
                print(f"[loader] Skipping {p}: {e}")
    return docs

def chunk_text(text: str, chunk_size: int = 800, overlap: int = 80) -> List[str]:
    """
    Simple, token-agnostic chunker. For production, swap with a tokenizer-aware splitter.
    """
    chunks = []
    start = 0
    n = len(text)
    while start < n:
        end = min(start + chunk_size, n)
        chunks.append(text[start:end])
        start = end - overlap
        if start < 0:
            start = 0
    return [c.strip() for c in chunks if c.strip()]
