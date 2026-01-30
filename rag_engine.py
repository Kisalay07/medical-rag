from __future__ import annotations

import os
from typing import Any, Dict, List, Tuple

from prompt import SYSTEM_INSTRUCTIONS, build_rag_prompt
from pinecone_store import PineconeRAGStore
from groq_client import GroqClient

from dotenv import load_dotenv
load_dotenv()

_TOP_K = int(os.getenv("TOP_K", "5"))


def _format_sources(matches: List[Dict[str, Any]]) -> str:
    # Unique pages (keep it short in UI)
    pages = []
    for m in matches:
        p = m.get("metadata", {}).get("page")
        if isinstance(p, int) and p not in pages:
            pages.append(p)
        if len(pages) >= 5:
            break
    if not pages:
        return ""
    pages_str = ", ".join(str(p) for p in pages)
    return f"\n\nSources: Medical_book.pdf (pages: {pages_str})"


def answer_question(question: str) -> str:
    store = PineconeRAGStore()
    groq = GroqClient()

    # Embed query and retrieve context
    q_vec = store.embed([question], input_type="query")[0]
    matches = store.query(q_vec, top_k=_TOP_K)

    context_parts: List[str] = []
    for m in matches:
        md = m.get("metadata", {}) or {}
        txt = md.get("text", "")
        page = md.get("page", None)
        if txt:
            prefix = f"[Page {page}] " if page else ""
            context_parts.append(prefix + txt)

    context = "\n\n".join(context_parts).strip()
    if not context:
        # Still answer safely, but say we don't have enough context
        user_prompt = (
            "Context:\n"
            "(No relevant context was retrieved from the book.)\n\n"
            f"Question:\n{question}\n\nAnswer:\n"
        )
    else:
        user_prompt = build_rag_prompt(context=context, question=question)

    messages = [
        {"role": "system", "content": SYSTEM_INSTRUCTIONS + "\n\nAlways include a short safety note at the end."},
        {"role": "user", "content": user_prompt},
    ]

    answer = groq.chat(messages, temperature=0.2, max_tokens=int(os.getenv("MAX_TOKENS", "800"))).strip()
    return answer + _format_sources(matches)
