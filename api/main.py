
from fastapi import FastAPI, Query
from pathlib import Path
from typing import Optional
from dotenv import load_dotenv
from ingestion.loader import read_text_files, chunk_text
from embeddings.embed import embed_texts
from rag.retriever import SimpleFAISSStore, VECTOR_DIR
from rag.pipeline import answer_question

load_dotenv()
app = FastAPI(title="Support GPT Agent")

@app.get("/ingest")
def ingest(dataroot: str = "data/sample_faqs"):
    root = Path(dataroot)
    docs = read_text_files(root)
    if not docs:
        return {"status": "no_docs_found", "path": str(root)}

    texts = []
    metas = []
    for doc_id, text in docs:
        chunks = chunk_text(text)
        for ch in chunks:
            texts.append(ch)
            metas.append({"source": doc_id})

    embs = embed_texts(texts)
    store = SimpleFAISSStore(dim=embs.shape[1])
    store.add(embs, texts, metas)
    store.save(VECTOR_DIR)
    return {"status": "ok", "chunks": len(texts), "vector_dir": str(VECTOR_DIR)}

@app.get("/ask")
def ask(question: str = Query(..., description="User question"), provider: Optional[str] = None):
    store = SimpleFAISSStore.load(VECTOR_DIR)
    resp = answer_question(store, question, provider=provider)
    return resp
