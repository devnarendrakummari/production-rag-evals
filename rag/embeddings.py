"""Deterministic hashing embeddings -- offline stand-in for a real model.

Production swap-in: sentence-transformers / OpenAI embeddings + FAISS,
ChromaDB, or Pinecone behind the same ``embed(text) -> list[float]``
interface. Hashing embeddings keep this demo dependency-free and fully
reproducible, at the cost of true semantic similarity.
"""
from __future__ import annotations

import hashlib
import math
import re

DIM = 256
STOP = {"the", "a", "an", "is", "are", "to", "of", "for", "and", "or", "in",
        "on", "with", "what", "how", "when", "can", "i", "my", "me", "do"}


def tokenize(text: str) -> list[str]:
    return [t for t in re.findall(r"[a-z0-9]+", text.lower()) if t not in STOP]


def embed(text: str, dim: int = DIM) -> list[float]:
    vec = [0.0] * dim
    for tok in tokenize(text):
        h = int(hashlib.md5(tok.encode()).hexdigest(), 16)
        vec[h % dim] += 1.0 if (h >> 8) % 2 == 0 else -1.0
    norm = math.sqrt(sum(v * v for v in vec)) or 1.0
    return [v / norm for v in vec]


def cosine(a: list[float], b: list[float]) -> float:
    return sum(x * y for x, y in zip(a, b))
