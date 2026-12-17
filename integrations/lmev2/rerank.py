"""Provence on LongMemEval-V2: re-rankers on one shared shortlist per question (the same candidates for every
re-ranker, as the paper draft asks when a first-stage index is needed).

Provence reads "question + context" windows of 512 tokens, so it cannot read a 1-3M-token haystack per question.
Each question's shortlist is the union of the best units of BM25, dense and CPC (each adds its top units until
--per-arm unit tokens, 8,000 by default, about two 4k excerpts). On that shortlist:

    provence      Provence alone (mean keep probability of a unit's tokens)
    cpc_fusion    0.75 z(CPC) + 0.25 z(Provence), the compressor service's fusion and weight
    dense_fusion  0.75 z(dense) + 0.25 z(Provence): does Provence help any first stage, or CPC in particular?

z-scores are taken over the shortlist. Packing, rendering and the rows are those of contexts.py (the rows also
keep the shortlist's size and whether the answer is in it). The plain arms of contexts.py need no shortlist: a
first stage restricted to its own top 8k keeps the same 4k excerpt.

    python -m integrations.lmev2.rerank --units logs_lmev2/units --out logs_lmev2/small/contexts.jsonl
"""

import argparse
import json
import time
from pathlib import Path

import numpy as np

from core.provence import ProvenceCompressor
from core.units import Unit
from integrations.amabench.data import count_tokens
from integrations.lmev2.contexts import (BM25, CPCIndex, DenseIndex, answer_phrases, pack, phrases_present, words)
from integrations.lmev2.data import load_questions, load_units, render

ARMS = ("provence", "cpc_fusion", "dense_fusion")
WEIGHT = 0.25  # the compressor service's Provence fusion weight (compress_server --weight)


def zscore(values: np.ndarray) -> np.ndarray:
    std = values.std()
    return (values - values.mean()) / std if std > 1e-12 else np.zeros_like(values)


def top_by_tokens(scores: np.ndarray, units: list[dict], limit: int) -> list[int]:
    picked, used = [], 0
    for index in np.argsort(-scores, kind="stable")[:20000].tolist():
        if used >= limit:
            break
        picked.append(index)
        used += units[index]["tokens"]
    return picked


def provence_units(units: list[dict], candidates: list[int]) -> list[Unit]:
    """The shortlist as Provence units in haystack order: a window never crosses a trajectory (session), and a
    state change starts a new labelled turn (the label is the unit's kind: goal, thought, action, tree)."""
    states: dict[tuple, int] = {}
    out = []
    for position, index in enumerate(candidates):
        unit = units[index]
        entry = states.setdefault((unit["t"], unit["s"]), len(states))
        out.append(Unit(id=position, text=unit["text"], role=unit["kind"], entry_index=entry, session=unit["t"],
                        tokens=unit["tokens"]))
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--units", default="logs_lmev2/units")
    parser.add_argument("--tier", default="small")
    parser.add_argument("--out", default="logs_lmev2/contexts.jsonl")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--per-arm", type=int, default=8000, help="unit tokens each first stage adds to the shortlist")
    parser.add_argument("--domains", default="web,enterprise")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions of each domain")
    args = parser.parse_args()

    arms = args.arms.split(",")
    questions = load_questions(Path(args.data))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["question_id"], r["arm"]) for r in map(json.loads, out.open(encoding="utf-8")) if not r["error"]}
    index_log = out.parent / "index.jsonl"
    provence = ProvenceCompressor()
    for domain in args.domains.split(","):
        units, metas = load_units(Path(args.units), domain, args.tier)
        items = sorted((q for q in questions.values() if q["domain"] == domain and not q.get("image")),
                       key=lambda q: q["id"])
        if args.limit:
            items = items[:args.limit]
        todo = [q for q in items if any((q["id"], arm) not in done for arm in arms)]
        if not todo:
            continue
        t0 = time.time()
        bm25 = BM25([words(u["text"]) for u in units])
        dense = DenseIndex(units)
        cpc = CPCIndex(units)
        build = time.time() - t0
        with index_log.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps({"domain": domain, "arm": "shortlist(bm25+dense+cpc)", "units": len(units),
                                   "unit_tokens": sum(u["tokens"] for u in units),
                                   "build_seconds": round(build, 1)}) + "\n")
        print(f"{domain}: bm25, dense and cpc indexes over {len(units)} units built in {build:.0f}s; "
              f"{len(todo)} questions", flush=True)
        with out.open("a", encoding="utf-8") as sink:
            for count, q in enumerate(todo, 1):
                start = time.perf_counter()
                first = {"bm25": bm25.scores(words(q["question"])), "dense": dense.scores(q["question"]),
                         "cpc": cpc.scores(q["question"])}
                candidates = sorted(set().union(*(top_by_tokens(s, units, args.per_arm) for s in first.values())))
                shortlist_ms = 1000 * (time.perf_counter() - start)
                phrases = answer_phrases(q)
                shortlist = {"shortlist_units": len(candidates),
                             "shortlist_tokens": sum(units[i]["tokens"] for i in candidates),
                             "answer_in_shortlist": phrases_present(render(units, metas, candidates), phrases)}
                p_start = time.perf_counter()
                p_scores = np.array(provence.score_units(provence_units(units, candidates), [q["question"]])[0])
                provence_ms = 1000 * (time.perf_counter() - p_start)
                local = {"provence": zscore(p_scores),
                         "cpc_fusion": (1 - WEIGHT) * zscore(first["cpc"][candidates]) + WEIGHT * zscore(p_scores),
                         "dense_fusion": (1 - WEIGHT) * zscore(first["dense"][candidates]) + WEIGHT * zscore(p_scores)}
                for arm in arms:
                    if (q["id"], arm) in done:
                        continue
                    row = {"question_id": q["id"], "domain": domain, "arm": arm, "budget": args.budget, "error": "",
                           **shortlist}
                    try:
                        scores = np.full(len(units), -np.inf)
                        scores[candidates] = local[arm]
                        kept = pack(units, metas, scores, args.budget)
                        kept = [i for i in kept if np.isfinite(scores[i])]
                        row["query_ms"] = round(shortlist_ms + provence_ms, 1)
                        text = render(units, metas, kept)
                        row.update(kept=kept, tokens=count_tokens(text), trajectories=len({units[i]["t"] for i in kept}),
                                   answer_in_context=phrases_present(text, phrases))
                    except Exception as caught:  # recorded, and retried on the next run
                        row["error"] = f"{type(caught).__name__}: {caught}"[:500]
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
                if count % 25 == 0:
                    print(f"  [{count}/{len(todo)}] shortlist {shortlist['shortlist_tokens']} tokens, "
                          f"provence {provence_ms:.0f} ms", flush=True)
        del bm25, dense, cpc


if __name__ == "__main__":
    main()
