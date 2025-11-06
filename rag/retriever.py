
import faiss, json
import numpy as np
from typing import List, Dict, Any
from pathlib import Path

VECTOR_DIR = Path("vectorstore")
VECTOR_DIR.mkdir(exist_ok=True)

class SimpleFAISSStore:
    def __init__(self, dim: int = 384):
        self.dim = dim
        self.index = faiss.IndexFlatIP(dim)
        self.docs: list[str] = []
        self.metadatas: list[dict] = []

    def add(self, embeddings: np.ndarray, texts: List[str], metadatas: List[Dict[str, Any]]):
        if embeddings.dtype != np.float32:
            embeddings = embeddings.astype("float32")
        self.index.add(embeddings)
        self.docs.extend(texts)
        self.metadatas.extend(metadatas)

    def search(self, query_emb: np.ndarray, k: int = 5):
        if query_emb.ndim == 1:
            query_emb = query_emb[None, :]
        if query_emb.dtype != np.float32:
            query_emb = query_emb.astype("float32")
        scores, idxs = self.index.search(query_emb, k)
        idxs = idxs[0].tolist()
        scores = scores[0].tolist()
        results = []
        for i, s in zip(idxs, scores):
            if i == -1:
                continue
            results.append({
                "text": self.docs[i],
                "metadata": self.metadatas[i],
                "score": float(s)
            })
        return results

    def save(self, path: Path = VECTOR_DIR):
        path.mkdir(exist_ok=True, parents=True)
        faiss.write_index(self.index, str(path / "index.faiss"))
        with open(path / "docstore.json", "w", encoding="utf-8") as f:
            json.dump({"docs": self.docs, "metadatas": self.metadatas}, f)

    @classmethod
    def load(cls, path: Path = VECTOR_DIR) -> "SimpleFAISSStore":
        with open(path / "docstore.json", "r", encoding="utf-8") as f:
            payload = json.load(f)
        dim = 384
        store = cls(dim=dim)
        store.index = faiss.read_index(str(path / "index.faiss"))
        store.docs = payload["docs"]
        store.metadatas = payload["metadatas"]
        return store
