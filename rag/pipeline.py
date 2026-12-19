"""End-to-end RAG pipeline + evaluation harness."""
from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path

from . import metrics
from .chunking import chunk_documents, load_documents
from .generation import MockLLM
from .retrieval import HybridRetriever


@dataclass
class RagResult:
    question: str
    answer: str
    retrieved_chunk_ids: list[str]
    retrieved_doc_ids: list[str]


class RagPipeline:
    def __init__(self, docs_dir: str | Path, top_k: int = 3):
        docs = load_documents(docs_dir)
        self.chunks = chunk_documents(docs)
        self.retriever = HybridRetriever(self.chunks)
        self.llm = MockLLM()
        self.top_k = top_k

    def ask(self, question: str) -> RagResult:
        hits = self.retriever.search(question, top_k=self.top_k)
        answer = self.llm.answer(question, hits)
        return RagResult(
            question=question,
            answer=answer,
            retrieved_chunk_ids=[h.chunk.chunk_id for h in hits],
            retrieved_doc_ids=[h.chunk.doc_id for h in hits],
        )

    def evaluate(self, eval_path: str | Path) -> dict:
        rows = []
        for line in Path(eval_path).read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            case = json.loads(line)
            result = self.ask(case["question"])
            hits = self.retriever.search(case["question"], top_k=self.top_k)
            contexts = [h.chunk.text for h in hits]
            rows.append({
                "question": case["question"],
                "answer": result.answer,
                "retrieved_doc_ids": result.retrieved_doc_ids,
                "context_precision": round(metrics.context_precision(
                    result.retrieved_doc_ids, case["relevant_doc_ids"]), 3),
                "context_recall": round(metrics.context_recall(
                    result.retrieved_doc_ids, case["relevant_doc_ids"]), 3),
                "faithfulness_proxy": round(metrics.faithfulness(
                    result.answer, contexts), 3),
                "answer_relevance_proxy": round(metrics.answer_relevance(
                    result.answer, case["question"]), 3),
                "keyword_coverage": round(metrics.keyword_coverage(
                    result.answer, case["expected_keywords"]), 3),
            })
        keys = ["context_precision", "context_recall", "faithfulness_proxy",
                "answer_relevance_proxy", "keyword_coverage"]
        aggregate = {k: round(sum(r[k] for r in rows) / max(1, len(rows)), 3)
                     for k in keys}
        return {"n_questions": len(rows), "aggregate": aggregate, "rows": rows}
