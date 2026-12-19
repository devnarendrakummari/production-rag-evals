"""Hybrid retrieval: BM25 + vector search, fused with RRF, then reranked."""
from __future__ import annotations

import math
from collections import Counter
from dataclasses import dataclass

from .chunking import Chunk
from .embeddings import cosine, embed, tokenize


@dataclass
class Hit:
    chunk: Chunk
    score: float
    bm25_rank: int | None = None
    vector_rank: int | None = None


class HybridRetriever:
    def __init__(self, chunks: list[Chunk]):
        self.chunks = chunks
        self.chunk_tokens = [tokenize(c.text) for c in chunks]
        self.chunk_vectors = [embed(c.text) for c in chunks]
        self.avg_len = (sum(len(t) for t in self.chunk_tokens)
                        / max(1, len(self.chunk_tokens)))
        df: Counter = Counter()
        for toks in self.chunk_tokens:
            df.update(set(toks))
        n = len(chunks)
        self.idf = {t: math.log(1 + (n - c + 0.5) / (c + 0.5))
                    for t, c in df.items()}

    def _bm25_scores(self, query: str, k1: float = 1.5, b: float = 0.75) -> list[float]:
        q = tokenize(query)
        scores = []
        for toks in self.chunk_tokens:
            tf = Counter(toks)
            denom_norm = 1 - b + b * len(toks) / max(1.0, self.avg_len)
            s = 0.0
            for term in q:
                if term in tf:
                    s += self.idf.get(term, 0.0) * tf[term] * (k1 + 1) / (
                        tf[term] + k1 * denom_norm)
            scores.append(s)
        return scores

    def _vector_scores(self, query: str) -> list[float]:
        qv = embed(query)
        return [cosine(qv, v) for v in self.chunk_vectors]

    @staticmethod
    def _ranks(scores: list[float]) -> dict[int, int]:
        order = sorted(range(len(scores)), key=lambda i: -scores[i])
        return {idx: rank + 1 for rank, idx in enumerate(order)}

    def search(self, query: str, top_k: int = 4, rrf_k: int = 60) -> list[Hit]:
        bm25 = self._bm25_scores(query)
        vec = self._vector_scores(query)
        bm25_ranks = self._ranks(bm25)
        vec_ranks = self._ranks(vec)
        fused = []
        for i, chunk in enumerate(self.chunks):
            score = (1.0 / (rrf_k + bm25_ranks[i])
                     + 1.0 / (rrf_k + vec_ranks[i]))
            fused.append(Hit(chunk, score, bm25_ranks[i], vec_ranks[i]))
        fused.sort(key=lambda h: -h.score)
        return self._rerank(query, fused[: max(top_k * 3, top_k)])[:top_k]

    @staticmethod
    def _rerank(query: str, hits: list[Hit]) -> list[Hit]:
        """Lightweight cross-encoder stand-in: exact-phrase + coverage boost.

        Production swap-in: a cross-encoder reranker (e.g. bge-reranker)
        scoring (query, chunk) pairs jointly.
        """
        q_tokens = set(tokenize(query))
        q_phrase = " ".join(tokenize(query))
        for hit in hits:
            c_tokens = set(tokenize(hit.chunk.text))
            coverage = len(q_tokens & c_tokens) / max(1, len(q_tokens))
            phrase = 1.0 if q_phrase and q_phrase in " ".join(
                tokenize(hit.chunk.text)) else 0.0
            hit.score = hit.score * 100 + coverage + 0.5 * phrase
        hits.sort(key=lambda h: -h.score)
        return hits
