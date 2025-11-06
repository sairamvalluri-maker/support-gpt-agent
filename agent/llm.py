
import os
from typing import List, Dict, Optional

def _format_fallback(contexts: List[Dict]) -> str:
    bullets = "\n".join(f"- {c['text'][:180].strip()}" for c in contexts[:3])
    return (
        "Here is a best-effort answer based on retrieved context (no API key detected).\n\n"
        f"Top context snippets:\n{bullets}\n\n"
        "If you provide an OPENAI_API_KEY, I'll generate a polished answer."
    )

def generate_answer(prompt: str, provider: Optional[str] = None, fallback_contexts: Optional[List[Dict]] = None) -> str:
    api_key = os.getenv("OPENAI_API_KEY")
    if api_key:
        try:
            from openai import OpenAI
            client = OpenAI(api_key=api_key)
            chat = client.chat.completions.create(
                model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
                messages=[
                    {"role": "system", "content": "You are a concise customer support assistant."},
                    {"role": "user", "content": prompt}
                ],
                temperature=0.1,
            )
            return chat.choices[0].message.content
        except Exception as e:
            return f"[LLM error] {e}\n\n" + _format_fallback(fallback_contexts or [])
    return _format_fallback(fallback_contexts or [])
