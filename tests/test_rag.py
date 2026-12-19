from pathlib import Path

from rag.chunking import chunk_documents, chunk_text, load_documents
from rag.metrics import (answer_relevance, context_precision, context_recall,
                         faithfulness, keyword_coverage)
from rag.pipeline import RagPipeline

BASE = Path(__file__).resolve().parent.parent


def test_chunking_overlap_and_ids():
    chunks = chunk_text("doc", " ".join(f"w{i}" for i in range(100)),
                        size=60, overlap=15)
    assert [c.chunk_id for c in chunks] == ["doc#0", "doc#1"]
    assert chunks[0].text.split()[-1] == "w59"
    assert chunks[1].text.split()[0] == "w45"  # 15-word overlap


def test_documents_load():
    docs = load_documents(BASE / "data" / "docs")
    assert len(docs) == 5
    assert chunk_documents(docs)


def test_retrieval_finds_relevant_doc():
    pipeline = RagPipeline(BASE / "data" / "docs")
    result = pipeline.ask("Within how many days can I return an unused item?")
    assert result.retrieved_doc_ids[0] == "returns-policy"
    assert "30 days" in result.answer
    assert "[returns-policy#" in result.answer  # citation present


def test_metrics():
    assert context_precision(["a", "b", "a"], ["a"]) == 2 / 3
    assert context_recall(["a", "b"], ["a", "c"]) == 0.5
    assert faithfulness("refunds take seven days",
                        ["refunds take seven days to process"]) == 1.0
    assert answer_relevance("support hours are 9 to 9",
                            "what are support hours") > 0.5
    assert keyword_coverage("within 30 days", ["30 days", "refund"]) == 0.5


def test_evaluation_harness_runs_and_scores():
    pipeline = RagPipeline(BASE / "data" / "docs")
    report = pipeline.evaluate(BASE / "data" / "eval.jsonl")
    assert report["n_questions"] == 10
    agg = report["aggregate"]
    assert agg["context_recall"] == 1.0
    assert agg["keyword_coverage"] >= 0.8
    assert agg["faithfulness_proxy"] >= 0.8
    assert 0.0 < agg["context_precision"] <= 1.0
