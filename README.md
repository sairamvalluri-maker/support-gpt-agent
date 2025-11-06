
# support-gpt-agent

LLM-powered customer support agent with a lightweight RAG pipeline, vector search, tool calling stubs, and a FastAPI backend. Designed to be clean, recruiter-friendly, and actually runnable.

## Features
- Simple ingestion of local docs (txt/pdf/markdown stubs)
- SentenceTransformer embeddings (`all-MiniLM-L6-v2`)
- FAISS vector index for retrieval
- RAG prompt assembly with context windows
- Optional OpenAI generation if `OPENAI_API_KEY` is set
- FastAPI REST API with `/ingest` and `/ask`
- Dockerfile for containerized run
- RAG evaluation starter (Ragas optional, not required to run)

## Quickstart

```bash
# 1) Setup
python -m venv .venv
source .venv/bin/activate  # on Windows: .venv\Scripts\activate
pip install -r requirements.txt

# 2) Add or edit content under data/sample_faqs/
#    Then build the vector index:
python scripts/bootstrap_vectorstore.py

# 3) Run the API
uvicorn api.main:app --reload

# 4) Ask a question
curl "http://localhost:8000/ask?question=How do I track my order?"
```

### OpenAI (optional)
If you set `OPENAI_API_KEY` in a `.env` file or your environment, the agent will generate an answer using retrieved context. Without it, you'll get a templated answer with the top contexts included for transparency.

## Project Structure
```
support-gpt-agent/
  data/
    sample_faqs/
  ingestion/
    loader.py
  embeddings/
    embed.py
  rag/
    retriever.py
    pipeline.py
  agent/
    tools.py
    llm.py
  api/
    main.py
  scripts/
    bootstrap_vectorstore.py
  docker/
    Dockerfile
  requirements.txt
  README.md
```
