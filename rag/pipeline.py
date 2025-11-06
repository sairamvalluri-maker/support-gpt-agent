
from typing import List, Dict
from embeddings.embed import embed_texts
from rag.retriever import SimpleFAISSStore
from agent.llm import generate_answer

def retrieve_context(store: SimpleFAISSStore, question: str, k: int = 5) -> List[Dict]:
    q_emb = embed_texts([question])
    return store.search(q_emb, k=k)

def build_prompt(question: str, contexts: List[Dict], max_chars: int = 2000) -> str:
    ctx = "\n\n".join([f"[{i+1}] {c['text']}" for i, c in enumerate(contexts)])
    ctx = ctx[:max_chars]
    prompt = (
        "You are a helpful support assistant. Use the CONTEXT to answer the QUESTION. "
        "If the answer is not in the context, say you don't know.\n\n"
        f"CONTEXT:\n{ctx}\n\nQUESTION: {question}\nANSWER:"
    )
    return prompt

def answer_question(store: SimpleFAISSStore, question: str, provider: str | None = None) -> Dict:
    contexts = retrieve_context(store, question, k=5)
    prompt = build_prompt(question, contexts)
    answer = generate_answer(prompt, provider=provider, fallback_contexts=contexts)
    return {
        "answer": answer,
        "contexts": contexts
    }
