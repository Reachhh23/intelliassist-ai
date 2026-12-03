"""Evaluate IntelliAssist AI on a labelled question set.

Measures, for each search mode (semantic / keyword / hybrid):
  * Hit@1, Hit@k - is a passage from the correct document, containing the
    answer, ranked first / within the top k?
  * MRR          - mean reciprocal rank of the first correct passage.
  * Answer accuracy - does the final answer contain the expected fact?
  * Abstention   - for out-of-scope questions, does it say "not found"?
  * Latency      - average seconds per question.

Usage:
    python evaluation/evaluate.py                       # free / offline mode
    python evaluation/evaluate.py --provider OpenAI     # uses OPENAI_API_KEY
    python evaluation/evaluate.py --provider Gemini     # uses GOOGLE_API_KEY
Results are written to evaluation/results/.
"""
from __future__ import annotations

import argparse
import csv
import json
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

from intelliassist import config  # noqa: E402
from intelliassist.assistant import Assistant  # noqa: E402
from intelliassist.embeddings import get_embeddings  # noqa: E402
from intelliassist.knowledge_base import SEARCH_MODES, KnowledgeBase  # noqa: E402
from intelliassist.llm import get_llm  # noqa: E402

NOT_FOUND_MARKERS = ("couldn't find", "could not find", "not in your documents", "no information")


def is_correct_passage(hit, item) -> bool:
    text = hit.doc.page_content.lower()
    return hit.source == item["source"] and all(k.lower() in text for k in item["answer_keywords"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--provider", default="Free (offline)", choices=["Free (offline)", "OpenAI", "Gemini"])
    ap.add_argument("--k", type=int, default=config.TOP_K)
    ap.add_argument("--docs", default=str(ROOT / "sample_docs"))
    ap.add_argument("--questions", default=str(ROOT / "evaluation" / "eval_questions.json"))
    args = ap.parse_args()

    emb = get_embeddings()
    kb = KnowledgeBase(emb)
    t0 = time.perf_counter()
    for p in sorted(Path(args.docs).glob("*.*")):
        if p.suffix.lstrip(".") in config.SUPPORTED_TYPES:
            kb.add_file(p.name, p.read_bytes())
    index_time = time.perf_counter() - t0

    key = os.getenv("OPENAI_API_KEY" if args.provider == "OpenAI" else "GOOGLE_API_KEY")
    llm = get_llm(args.provider, key)
    items = json.loads(Path(args.questions).read_text(encoding="utf-8"))
    in_scope = [i for i in items if i["source"]]
    out_scope = [i for i in items if not i["source"]]

    summary_rows, detail_rows = [], []
    for mode in SEARCH_MODES:
        bot = Assistant(kb, llm, args.provider, top_k=args.k, search_mode=mode)
        hit1 = hitk = rr = correct = abstained = 0
        latency = []
        for item in items:
            ans = bot.ask(item["question"])
            latency.append(ans.seconds)
            said_not_found = any(m in ans.text.lower() for m in NOT_FOUND_MARKERS)
            if item["source"] is None:
                abstained += said_not_found
                ok = said_not_found
                rank = None
            else:
                ranks = [r for r, h in enumerate(ans.hits, start=1) if is_correct_passage(h, item)]
                rank = ranks[0] if ranks else None
                hit1 += rank == 1
                hitk += rank is not None
                rr += 1 / rank if rank else 0
                ok = all(k.lower() in ans.text.lower() for k in item["answer_keywords"])
                correct += ok
            detail_rows.append({"mode": mode, "question": item["question"],
                                "expected_source": item["source"] or "(out of scope)",
                                "rank_of_correct_passage": rank or "-", "answer_correct": ok,
                                "seconds": round(ans.seconds, 3),
                                "answer": ans.text.replace("\n", " ")[:300]})
        n = len(in_scope)
        summary_rows.append({
            "Search mode": mode,
            "Hit@1": f"{hit1 / n:.0%}", f"Hit@{args.k}": f"{hitk / n:.0%}", "MRR": f"{rr / n:.2f}",
            "Answer accuracy": f"{correct / n:.0%}",
            "Abstention (out-of-scope)": f"{abstained}/{len(out_scope)}",
            "Avg latency (s)": f"{sum(latency) / len(latency):.3f}",
        })

    out = ROOT / "evaluation" / "results"
    out.mkdir(parents=True, exist_ok=True)
    with open(out / "details.csv", "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(detail_rows[0]))
        w.writeheader()
        w.writerows(detail_rows)

    headers = list(summary_rows[0])
    table = ["| " + " | ".join(headers) + " |", "|" + "---|" * len(headers)]
    table += ["| " + " | ".join(str(r[h]) for h in headers) + " |" for r in summary_rows]
    report = "\n".join([
        "# IntelliAssist AI - Evaluation Results", "",
        f"- Embeddings: {getattr(emb, 'name', type(emb).__name__)}",
        f"- Answer engine: {args.provider}",
        f"- Documents: {len(kb.sources)} ({len(kb.chunks)} chunks), indexed in {index_time:.2f}s",
        f"- Questions: {len(in_scope)} answerable + {len(out_scope)} out-of-scope, top-k = {args.k}", "",
        *table, "",
        "Hit@1 / Hit@k: correct passage ranked first / in top k. MRR: mean reciprocal rank.",
        "Answer accuracy: expected fact appears in the final answer.",
        "Per-question results: details.csv",
    ])
    (out / "results.md").write_text(report, encoding="utf-8")
    print(report)


if __name__ == "__main__":
    main()
