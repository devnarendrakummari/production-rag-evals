"""Answer generation abstraction with a grounded mock LLM.

The mock is extractive: it composes the answer only from retrieved chunk
sentences and cites chunk IDs, so faithfulness is measurable offline.
Production swap-in: OpenAI / LLaMA / Mistral / Claude with a
cite-your-sources prompt behind the same interface.
"""
from __future__ import annotations

import re

from .embeddings import tokenize
from .retrieval import Hit


class MockLLM:
    def answer(self, question: str, hits: list[Hit]) -> str:
        if not hits:
            return "I don't have enough information to answer that."
        q = set(tokenize(question))
        best_sentences: list[tuple[float, str, str]] = []
        for hit in hits:
            for sent in re.split(r"(?<=[.!?])\s+", hit.chunk.text):
                s_tokens = set(tokenize(sent))
                if not s_tokens:
                    continue
                overlap = len(q & s_tokens) / max(1, len(q))
                best_sentences.append((overlap, sent.strip(), hit.chunk.chunk_id))
        best_sentences.sort(key=lambda x: -x[0])
        picked, seen = [], set()
        for overlap, sent, cid in best_sentences:
            if overlap == 0 or sent in seen:
                continue
            picked.append(f"{sent} [{cid}]")
            seen.add(sent)
            if len(picked) == 2:
                break
        if not picked:
            top = hits[0]
            return f"{top.chunk.text.split('.')[0].strip()}. [{top.chunk.chunk_id}]"
        return " ".join(picked)
