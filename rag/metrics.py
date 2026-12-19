"""Evaluation metrics -- lightweight proxies, honestly labelled.

These mirror the *intent* of RAGAS metrics (context precision/recall,
faithfulness, answer relevancy) but are deterministic token-overlap
proxies so the demo runs offline with no API keys. In production I use
RAGAS / LLM-as-a-Judge with a real judge model; the harness shape --
dataset in, per-question scores + aggregate out -- is identical, so
swapping the scorer does not change the pipeline or the report format.
"""
from __future__ import annotations

from .embeddings import tokenize


def context_precision(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Proxy: fraction of retrieved chunks from relevant documents."""
    if not retrieved_doc_ids:
        return 0.0
    relevant = set(relevant_doc_ids)
    return sum(1 for d in retrieved_doc_ids if d in relevant) / len(retrieved_doc_ids)


def context_recall(retrieved_doc_ids: list[str], relevant_doc_ids: list[str]) -> float:
    """Proxy: fraction of relevant documents retrieved at least once."""
    if not relevant_doc_ids:
        return 0.0
    return len(set(retrieved_doc_ids) & set(relevant_doc_ids)) / len(set(relevant_doc_ids))


def faithfulness(answer: str, contexts: list[str]) -> float:
    """Proxy: fraction of answer content tokens supported by the contexts."""
    answer_tokens = set(tokenize(answer))
    if not answer_tokens:
        return 0.0
    context_tokens: set[str] = set()
    for c in contexts:
        context_tokens |= set(tokenize(c))
    return len(answer_tokens & context_tokens) / len(answer_tokens)


def answer_relevance(answer: str, question: str) -> float:
    """Proxy: question-token coverage in the answer."""
    q = set(tokenize(question))
    if not q:
        return 0.0
    return len(q & set(tokenize(answer))) / len(q)


def keyword_coverage(answer: str, expected_keywords: list[str]) -> float:
    """Fraction of expected answer keywords present (case-insensitive)."""
    if not expected_keywords:
        return 0.0
    low = answer.lower()
    return sum(1 for k in expected_keywords if k.lower() in low) / len(expected_keywords)
