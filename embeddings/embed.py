
from sentence_transformers import SentenceTransformer
from functools import lru_cache
import numpy as np

@lru_cache(maxsize=1)
def get_embedder(model_name: str = "sentence-transformers/all-MiniLM-L6-v2") -> SentenceTransformer:
    return SentenceTransformer(model_name)

def embed_texts(texts: list[str]) -> np.ndarray:
    model = get_embedder()
    embs = model.encode(texts, normalize_embeddings=True)
    return embs
