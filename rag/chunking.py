"""Document loading and chunking with overlap."""
from __future__ import annotations

import re
from dataclasses import dataclass
from pathlib import Path


@dataclass(frozen=True)
class Chunk:
    chunk_id: str
    doc_id: str
    text: str


def load_documents(docs_dir: str | Path) -> dict[str, str]:
    docs = {}
    for path in sorted(Path(docs_dir).glob("*.md")):
        docs[path.stem] = path.read_text(encoding="utf-8")
    return docs


def chunk_text(doc_id: str, text: str, size: int = 60, overlap: int = 15) -> list[Chunk]:
    """Word-window chunking. size/overlap are in words."""
    words = re.findall(r"\S+", text)
    if not words:
        return []
    step = max(1, size - overlap)
    chunks = []
    for i, start in enumerate(range(0, len(words), step)):
        window = words[start:start + size]
        if not window:
            break
        chunks.append(Chunk(f"{doc_id}#{i}", doc_id, " ".join(window)))
        if start + size >= len(words):
            break
    return chunks


def chunk_documents(docs: dict[str, str], size: int = 60, overlap: int = 15) -> list[Chunk]:
    out: list[Chunk] = []
    for doc_id, text in docs.items():
        out.extend(chunk_text(doc_id, text, size=size, overlap=overlap))
    return out
