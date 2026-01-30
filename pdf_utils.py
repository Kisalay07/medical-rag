from __future__ import annotations

import re
from dataclasses import dataclass
from typing import Iterable, List, Tuple

from pypdf import PdfReader


def clean_text(s: str) -> str:
    s = s.replace("\x00", " ")
    s = re.sub(r"\s+", " ", s).strip()
    return s


def chunk_text(text: str, chunk_size: int = 500, overlap: int = 20) -> List[str]:
    """Simple character-based chunking (keeps dependencies light for Render)."""
    text = text.strip()
    if not text:
        return []

    if chunk_size <= 0:
        return [text]

    overlap = max(0, min(overlap, chunk_size - 1))
    chunks: List[str] = []
    start = 0
    n = len(text)

    while start < n:
        end = min(n, start + chunk_size)
        chunks.append(text[start:end])
        if end == n:
            break
        start = end - overlap

    return chunks


@dataclass
class PageChunk:
    page: int
    chunk_id: int
    text: str


def iter_pdf_chunks(pdf_path: str, chunk_size: int = 500, overlap: int = 20) -> Iterable[PageChunk]:
    reader = PdfReader(pdf_path)
    for i, page in enumerate(reader.pages, start=1):
        raw = page.extract_text() or ""
        raw = clean_text(raw)
        if len(raw) < 40:
            continue

        chunks = chunk_text(raw, chunk_size=chunk_size, overlap=overlap)
        for j, c in enumerate(chunks, start=1):
            c = clean_text(c)
            if len(c) < 40:
                continue
            yield PageChunk(page=i, chunk_id=j, text=c)
