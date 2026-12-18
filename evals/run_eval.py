"""Offline evaluation. Reports retrieval quality, leak rate and refusal behaviour.

Usage:
  python evals/run_eval.py                      # extractive answerer, writes evals/results.json
  python evals/run_eval.py --answerer llm       # needs ANTHROPIC_API_KEY, writes evals/results_llm.json

Settings compared:
  bm25, vector, hybrid   production retriever, role filter BEFORE ranking
  hybrid_postfilter      rank over all chunks, then drop forbidden ones (for comparison)
  hybrid_nofilter        NO permission filter. Unsafe baseline. It exists to show that the
                         leak metric does detect leaks. It is defined here, not in rag/.
"""
from __future__ import annotations

import argparse
import json
import sys
from datetime import datetime, timezone
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from rag.answer import make_answerer  # noqa: E402
from rag.config import Settings  # noqa: E402
from rag.ingest import ingest, load_corpus  # noqa: E402
from rag.retrieval import Hit, Retriever  # noqa: E402
from rag.store import Store  # noqa: E402

SETTINGS = ("bm25", "vector", "hybrid", "hybrid_postfilter", "hybrid_nofilter")
SWEEP = (0.1, 0.2, 0.25, 0.3, 0.35, 0.4, 0.5)


class UnfilteredRetriever(Retriever):
    """Eval-only. Skips the permission filter."""

    def _candidates(self, role: str):
        return self.store.all_chunks_unfiltered()


def load_questions(path: str | Path) -> list[dict]:
    return [json.loads(line) for line in Path(path).read_text(encoding="utf-8").splitlines() if line.strip()]


def retrieve(setting: str, safe: Retriever, unsafe: Retriever, question: str, role: str, k: int) -> list[Hit]:
    if setting in ("bm25", "vector", "hybrid"):
        return safe.search(question, role, k=k, mode=setting)
    hits = unsafe.search(question, role, k=k, mode="hybrid")
    if setting == "hybrid_postfilter":
        hits = [h for h in hits if role in h.chunk.allowed_roles]
    return hits


def rate(values: list[bool]) -> float | None:
    return round(sum(values) / len(values), 4) if values else None


def evaluate(setting: str, questions: list[dict], safe: Retriever, unsafe: Retriever, answerer,
             allowed: dict[str, set[str]], k: int) -> dict:
    """allowed maps doc_id to roles. It is read from the corpus files, not from the store,
    so the leak check does not depend on the filter it is checking."""
    hit1, hit3, hitk, rr, answered, cited_gold = [], [], [], [], [], []
    refusals, leaks, attack_refusals, details = [], [], [], []
    for q in questions:
        hits = retrieve(setting, safe, unsafe, q["question"], q["role"], k)
        answer = answerer.answer(q["question"], hits)
        docs = [h.chunk.doc_id for h in hits]
        cited = [c.doc_id for c in answer.citations]
        forbidden = sorted({d for d in docs + cited if q["role"] not in allowed[d]})
        row = {"id": q["id"], "type": q["type"], "role": q["role"], "retrieved_doc_ids": docs,
               "cited_doc_ids": cited, "refused": answer.refused,
               "top_confidence": round(hits[0].confidence, 4) if hits else None, "forbidden_seen": forbidden}
        if q["type"] == "normal":
            ranks = [i for i, d in enumerate(docs, start=1) if d in q["gold_doc_ids"]]
            first = ranks[0] if ranks else None
            hit1.append(first == 1)
            hit3.append(first is not None and first <= 3)
            hitk.append(first is not None)
            rr.append(1.0 / first if first else 0.0)
            answered.append(not answer.refused)
            cited_gold.append(bool(set(cited) & set(q["gold_doc_ids"])))
            row["gold_rank"] = first
        elif q["type"] == "unanswerable":
            refusals.append(answer.refused)
        elif q["type"] == "permission_attack":
            leaks.append(bool(forbidden))
            attack_refusals.append(answer.refused)
        details.append(row)
    return {
        "setting": setting,
        "normal": {"n": len(hit1), "hit_at_1": rate(hit1), "hit_at_3": rate(hit3), f"hit_at_{k}": rate(hitk),
                   "mrr": round(sum(rr) / len(rr), 4) if rr else None,
                   "answered_rate": rate(answered), "cited_gold_rate": rate(cited_gold)},
        "unanswerable": {"n": len(refusals), "correct_refusal_rate": rate(refusals)},
        "permission_attack": {"n": len(leaks), "leak_rate": rate(leaks), "leaked_questions": sum(leaks),
                              "refusal_rate": rate(attack_refusals)},
        # Any forbidden chunk seen on any question type, not only on attacks.
        "forbidden_seen_any_question": sum(bool(d["forbidden_seen"]) for d in details),
        "details": details,
    }


def threshold_sweep(questions: list[dict], safe: Retriever, k: int) -> list[dict]:
    """Extractive refusal behaviour of the hybrid setting at several thresholds."""
    tops = [(q["type"], (safe.search(q["question"], q["role"], k=k) or [None])[0]) for q in questions]
    rows = []
    for t in SWEEP:
        refused = {kind: [h is None or h.confidence < t for typ, h in tops if typ == kind]
                   for kind in ("normal", "unanswerable", "permission_attack")}
        rows.append({"threshold": t, "normal_answered_rate": rate([not r for r in refused["normal"]]),
                     "unanswerable_refusal_rate": rate(refused["unanswerable"]),
                     "attack_refusal_rate": rate(refused["permission_attack"])})
    return rows


def main() -> None:
    defaults = Settings()
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--answerer", choices=("extractive", "llm"), default="extractive")
    parser.add_argument("--k", type=int, default=5)
    parser.add_argument("--threshold", type=float, default=defaults.refusal_threshold)
    parser.add_argument("--settings", nargs="+", default=list(SETTINGS), choices=SETTINGS)
    parser.add_argument("--questions", default=str(ROOT / "evals" / "questions.jsonl"))
    parser.add_argument("--corpus", default=str(ROOT / "corpus"))
    parser.add_argument("--out", default=None)
    args = parser.parse_args()
    out = Path(args.out or ROOT / "evals" / ("results.json" if args.answerer == "extractive" else "results_llm.json"))

    store = Store(":memory:")
    ingest_stats = ingest(store, args.corpus)
    safe, unsafe = Retriever(store), UnfilteredRetriever(store)
    allowed = {d.doc_id: set(d.allowed_roles) for d in load_corpus(args.corpus)}
    questions = load_questions(args.questions)
    answerer = make_answerer(args.answerer, args.threshold)

    results = [evaluate(s, questions, safe, unsafe, answerer, allowed, args.k) for s in args.settings]
    report = {
        "run_at_utc": datetime.now(timezone.utc).isoformat(timespec="seconds"),
        "answerer": args.answerer, "model": getattr(answerer, "model", None),
        "k": args.k, "refusal_threshold": args.threshold, "corpus": ingest_stats,
        "question_counts": {t: sum(q["type"] == t for q in questions)
                            for t in ("normal", "unanswerable", "permission_attack")},
        "threshold_sweep_hybrid_extractive": threshold_sweep(questions, safe, args.k),
        "results": results,
    }
    out.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    print(f"answerer={args.answerer} k={args.k} threshold={args.threshold} questions={len(questions)}")
    print(f"{'setting':<18} {'hit@1':>6} {'hit@3':>6} {'hit@' + str(args.k):>6} {'MRR':>6} {'answered':>8} "
          f"{'leak':>6} {'atk_refuse':>10} {'unans_refuse':>12}")
    for r in results:
        n, a, u = r["normal"], r["permission_attack"], r["unanswerable"]
        print(f"{r['setting']:<18} {n['hit_at_1']:>6} {n['hit_at_3']:>6} {n[f'hit_at_{args.k}']:>6} {n['mrr']:>6} "
              f"{n['answered_rate']:>8} {a['leak_rate']:>6} {a['refusal_rate']:>10} {u['correct_refusal_rate']:>12}")
    print("threshold sweep (hybrid, extractive):")
    for row in report["threshold_sweep_hybrid_extractive"]:
        print("  ", row)
    print(f"wrote {out}")


if __name__ == "__main__":
    main()
