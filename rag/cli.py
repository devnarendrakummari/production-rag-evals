"""CLI: ask a question or run the evaluation harness.

    python -m rag.cli ask "How many days do I have to return an item?"
    python -m rag.cli eval
    python -m rag.cli eval --json
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

from .pipeline import RagPipeline

BASE = Path(__file__).resolve().parent.parent


def main() -> None:
    parser = argparse.ArgumentParser(prog="rag")
    sub = parser.add_subparsers(dest="cmd", required=True)
    ask = sub.add_parser("ask")
    ask.add_argument("question")
    ev = sub.add_parser("eval")
    ev.add_argument("--json", action="store_true")
    ev.add_argument("--top-k", type=int, default=3)
    args = parser.parse_args()

    pipeline = RagPipeline(BASE / "data" / "docs",
                           top_k=getattr(args, "top_k", 3))
    if args.cmd == "ask":
        result = pipeline.ask(args.question)
        print(f"Q: {result.question}")
        print(f"A: {result.answer}")
        print(f"Retrieved: {', '.join(result.retrieved_chunk_ids)}")
    else:
        report = pipeline.evaluate(BASE / "data" / "eval.jsonl")
        if args.json:
            print(json.dumps(report, indent=2))
            return
        print(f"Evaluated {report['n_questions']} questions "
              f"(top_k={pipeline.top_k}, {len(pipeline.chunks)} chunks)")
        print(f"{'metric':<26} score")
        print("-" * 34)
        for name, score in report["aggregate"].items():
            print(f"{name:<26} {score:.3f}")
        print("\nPer-question context precision / recall / keyword coverage:")
        for row in report["rows"]:
            print(f"  {row['context_precision']:.2f} / "
                  f"{row['context_recall']:.2f} / "
                  f"{row['keyword_coverage']:.2f}  {row['question']}")


if __name__ == "__main__":
    main()
