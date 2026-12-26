"""Measure retrieval, and optionally the written answers.

    python -m evals.run
    python -m evals.run --answers --limit 10

A retrieved passage counts as correct when it contains the labelled evidence.
"""
import argparse
import json
import re
import statistics
import time
from pathlib import Path

from app.answer import write_answer
from app.db import SessionLocal
from app.llm import LLMError, get_embedder, get_llm
from app.search import SearchIndex


def squash(text: str) -> str:
    return re.sub(r"\s+", " ", text).lower()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--answers", action="store_true", help="also call the LLM")
    parser.add_argument("--limit", type=int, help="number of questions for --answers")
    parser.add_argument("--delay", type=float, default=0, help="seconds between LLM calls, for rate-limited keys")
    args = parser.parse_args()
    items = json.loads((Path(__file__).parent / "questions.json").read_text(encoding="utf-8"))
    answerable = [i for i in items if i["evidence"]]

    with SessionLocal() as db:
        index = SearchIndex(db, get_embedder())
        print(f"{len(index.chunks)} chunks, {len(answerable)} answerable questions, "
              f"vectors: {'API embeddings' if index.embedder else 'local LSA'}")
        print(f"{'mode':10}{'hit@1':>8}{'hit@5':>8}{'MRR@10':>8}{'median ms':>11}")
        for mode in ("keyword", "vector", "hybrid"):
            ranks, times = [], []
            for item in answerable:
                start = time.perf_counter()
                hits = index.search(db, item["q"], k=10, mode=mode)
                times.append((time.perf_counter() - start) * 1000)
                ranks.append(next((n for n, h in enumerate(hits, 1) if squash(item["evidence"]) in squash(h.chunk.text)), None))
            hit = lambda k: sum(r is not None and r <= k for r in ranks) / len(ranks)
            mrr = sum(1 / r for r in ranks if r) / len(ranks)
            print(f"{mode:10}{hit(1):8.1%}{hit(5):8.1%}{mrr:8.3f}{statistics.median(times):11.1f}")
            if mode == "hybrid":
                missed = [i["q"] for i, r in zip(answerable, ranks) if r is None or r > 5]
        print("\nHybrid misses in the top 5:", *missed, sep="\n  - ")

        if not args.answers:
            return
        llm = get_llm()
        if llm is None:
            raise SystemExit("Set LLM_API_KEY and LLM_MODEL first")
        # Spread a limited run over both answerable and unanswerable questions.
        step = max(1, len(items) // args.limit) if args.limit else 1
        chosen = items[::step][: args.limit]
        answered = refused = failed = answerable_n = unanswerable_n = 0
        for item in chosen:
            try:
                result = write_answer(item["q"], index.search(db, item["q"]), llm)
            except LLMError as exc:
                print(f"  {item['q']}: {exc}")
                failed += 1
                continue
            finally:
                time.sleep(args.delay)
            found = result["found"]
            answerable_n += bool(item["evidence"])
            unanswerable_n += not item["evidence"]
            print(f"\nQ: {item['q']}\nA: {result['answer']}")
            answered += bool(item["evidence"]) and found
            refused += not item["evidence"] and not found
        print(f"\nAnswered with a verified quote: {answered}/{answerable_n}")
        print(f"Correctly refused: {refused}/{unanswerable_n}   failed calls: {failed}")
        print("Verified quotes prove the source, not that the answer is right. Read the answers too.")
        print("usage:", llm.usage)


if __name__ == "__main__":
    main()
