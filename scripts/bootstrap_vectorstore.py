
from pathlib import Path
from ingestion.loader import read_text_files, chunk_text
from embeddings.embed import embed_texts
from rag.retriever import SimpleFAISSStore, VECTOR_DIR

def main():
    root = Path("data/sample_faqs")
    docs = read_text_files(root)
    if not docs:
        print(f"No docs found under {root.resolve()}")
        return
    texts, metas = [], []
    for doc_id, text in docs:
        for ch in chunk_text(text):
            texts.append(ch)
            metas.append({"source": doc_id})
    embs = embed_texts(texts)
    store = SimpleFAISSStore(dim=embs.shape[1])
    store.add(embs, texts, metas)
    store.save(VECTOR_DIR)
    print(f"Indexed {len(texts)} chunks into {VECTOR_DIR}")

if __name__ == "__main__":
    main()
