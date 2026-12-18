"""Budget sweep on LongMemEval-V2: does a ranker's excerpt hold the answer as the budget grows from 4k to 64k?
No reader: the measure is the retrieval check of contexts.py (every phrase of a phrase-set answer appears in the
rendered excerpt), plus the share of the answer's phrases present.

The hypothesis under test: BM25 is strong while the question's distinctive keywords still pick units; once those
units are in the excerpt, the rest of its budget is filled by common words (near random), while a learned ranker
(CPC, dense) keeps ranking every unit. Each BM25 row records how many unit tokens contain a distinctive query
keyword (a term in under 1% of the units), the point where its keywords run out.

Arms, one index build each per domain, packed and rendered as in contexts.py at every budget:
    random, bm25, dense, cpc    as in contexts.py
    cpcq, cpcq0                 the CPC scorer with a CPC-trained newer base (integrations/cpctrain: --cpcq-base,
                                adapter --cpcq-adapter/final) and its untrained control (--cpcq-adapter/step0)
    --tag T                     names the dense, cpcq and cpcq0 rows dense+T etc., so a run on another base
                                (--dense-base, --cpcq-base) sits beside the earlier rows in the same file
    provence                    Provence on a shortlist (the union of the BM25, dense and CPC top units, each up
                                to the largest budget in unit tokens), as in rerank.py

    python -m integrations.lmev2.budget_sweep --units logs_lmev2/units --out logs_lmev2/budget/rows.jsonl
    python -m integrations.lmev2.budget_sweep --out logs_lmev2/budget/rows.jsonl --summary
"""

import argparse
import json
import math
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from integrations.amabench.data import count_tokens
from integrations.lmev2.contexts import BM25, CPCIndex, DenseIndex, answer_phrases, pack, words
from integrations.lmev2.data import load_questions, load_units, render

ARMS = ("random", "bm25", "dense", "cpc", "cpcq0", "cpcq", "provence")


def phrase_share(text: str, phrases: list[str]) -> float:
    flat = " ".join(text.lower().split())
    return sum(" ".join(p.split()) in flat for p in phrases) / len(phrases)


def distinctive_tokens(index: BM25, units: list[dict], query: list[str], share: float = 0.01) -> int:
    hit = set()
    for term in set(query):
        if term in index.postings and len(index.postings[term][0]) < share * index.n:
            hit.update(index.postings[term][0].tolist())
    return sum(units[i]["tokens"] for i in hit)


def mcnemar(b: int, c: int) -> float:
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(0, min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def summary(path: Path, pairs: str = "") -> None:
    rows = [r for r in map(json.loads, path.open(encoding="utf-8")) if not r["error"]]
    cell = defaultdict(dict)  # (arm, budget) -> question -> row
    for r in rows:
        cell[(r["arm"], r["budget"])][r["question_id"]] = r
    arms = [a for a in ARMS if any(k[0] == a for k in cell)] + sorted({k[0] for k in cell} - set(ARMS))
    budgets = sorted({k[1] for k in cell})
    n = len(next(iter(cell.values()))) if cell else 0
    print(f"answer in context (every phrase present), % of phrase-set questions; n = {n} per cell")
    print(f"{'arm':<10}" + "".join(f"{b:>9}" for b in budgets))
    for arm in arms:
        print(f"{arm:<10}" + "".join(f"{100 * np.mean([r['answer_in_context'] for r in cell[(arm, b)].values()]):9.1f}"
                                     if (arm, b) in cell else f"{'-':>9}" for b in budgets))
    print("\nshare of answer phrases present, mean %")
    print(f"{'arm':<10}" + "".join(f"{b:>9}" for b in budgets))
    for arm in arms:
        print(f"{arm:<10}" + "".join(f"{100 * np.mean([r['phrase_share'] for r in cell[(arm, b)].values()]):9.1f}"
                                     if (arm, b) in cell else f"{'-':>9}" for b in budgets))
    print("\npaired comparisons (answer in context; points, wins/losses, exact McNemar p), against bm25 "
          "unless named:")
    comparisons = [(arm, "bm25") for arm in arms if arm != "bm25"]
    comparisons += [tuple(p.split(":")) for p in pairs.split(",") if p]
    for arm, ref in comparisons:
        parts = []
        for b in budgets:
            base, other = cell.get((ref, b), {}), cell.get((arm, b), {})
            common = sorted(set(base) & set(other))
            if not common:
                continue
            wins = sum(other[q]["answer_in_context"] and not base[q]["answer_in_context"] for q in common)
            losses = sum(base[q]["answer_in_context"] and not other[q]["answer_in_context"] for q in common)
            parts.append(f"{b}: {100 * (wins - losses) / len(common):+.1f} ({wins}/{losses}, p {mcnemar(wins, losses):.3f})")
        name = arm if ref == "bm25" else f"{arm} vs {ref}"
        print(f"  {name:<9} " + "  ".join(parts))
    bm = list(cell.get(("bm25", budgets[0]), {}).values()) if budgets else []
    if bm:
        for field, label in (("bm25_distinctive_tokens", "<1%"), ("bm25_rare_tokens", "<0.1%")):
            d = np.array([r.get(field, np.nan) for r in bm], dtype=float)
            if np.isnan(d).all():
                continue
            print(f"\nBM25 keyword units (a query term in {label} of units), unit tokens per question: "
                  f"median {np.nanmedian(d):.0f}, quartiles {np.nanpercentile(d, 25):.0f}-{np.nanpercentile(d, 75):.0f}; "
                  + ", ".join(f"under {b}: {100 * np.nanmean(d < b):.0f}%" for b in budgets))
    shortlist = [r for (a, _), qs in cell.items() if a == "provence" for r in qs.values()]
    if shortlist:
        print(f"provence shortlist: answer in it {100 * np.mean([r['answer_in_shortlist'] for r in shortlist]):.1f}%, "
              f"median {np.median([r['shortlist_tokens'] for r in shortlist]):.0f} unit tokens")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--units", default="logs_lmev2/units")
    parser.add_argument("--tier", default="small")
    parser.add_argument("--out", default="logs_lmev2/budget/rows.jsonl")
    parser.add_argument("--arms", default=",".join(ARMS))
    parser.add_argument("--budgets", default="4000,8000,16000,32000,64000")
    parser.add_argument("--domains", default="web,enterprise")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions of each domain")
    parser.add_argument("--cpcq-base", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--cpcq-adapter", default="logs_cpctrain/qwen3-emb-0.6b")
    parser.add_argument("--cpcq-cache", default=None, help="Hugging Face cache holding --cpcq-base")
    parser.add_argument("--dense-base", default=None, help="base model of the dense arm (default: replay's 0.6B)")
    parser.add_argument("--tag", default="", help="suffix of the dense, cpcq and cpcq0 rows' arm names")
    parser.add_argument("--summary", action="store_true", help="print the summary of --out and stop")
    parser.add_argument("--pairs", default="", help="extra paired comparisons for --summary, as arm:ref,arm:ref")
    args = parser.parse_args()

    out = Path(args.out)
    if args.summary:
        summary(out, args.pairs)
        return
    arms = args.arms.split(",")
    budgets = [int(b) for b in args.budgets.split(",")]

    def label(arm: str) -> str:  # the arm name its rows carry
        return arm + args.tag if arm in ("dense", "cpcq", "cpcq0") else arm

    questions = load_questions(Path(args.data))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["question_id"], r["arm"], r["budget"]) for r in map(json.loads, out.open(encoding="utf-8"))
                if not r["error"]}
    provence = None
    if "provence" in arms:
        from core.provence import ProvenceCompressor
        from integrations.lmev2.rerank import provence_units, top_by_tokens

        provence = ProvenceCompressor()
    for domain in args.domains.split(","):
        units, metas = load_units(Path(args.units), domain, args.tier)
        items = sorted((q for q in questions.values() if q["domain"] == domain and not q.get("image")
                        and answer_phrases(q)), key=lambda q: q["id"])
        if args.limit:
            items = items[:args.limit]
        todo = [q for q in items if any((q["id"], label(a), b) not in done for a in arms for b in budgets)]
        if not todo:
            continue
        t0 = time.time()
        need = set(arms) | ({"bm25", "dense", "cpc"} if "provence" in arms else set())
        index = {}
        if "bm25" in need:
            index["bm25"] = BM25([words(u["text"]) for u in units])
        if "dense" in need:
            if args.dense_base:
                from integrations.cpctrain.train import local_path

                index["dense"] = DenseIndex(units, model=local_path(args.dense_base, args.cpcq_cache))
            else:
                index["dense"] = DenseIndex(units)
        if "cpc" in need:
            index["cpc"] = CPCIndex(units)
        for name, step in (("cpcq", "final"), ("cpcq0", "step0")):
            if name in need:
                from integrations.cpctrain.train import local_path

                base = local_path(args.cpcq_base, args.cpcq_cache)
                index[name] = CPCIndex(units, base_model=base, tokenizer_id=base,
                                       lora_id=str(Path(args.cpcq_adapter) / step))
        print(f"{domain}: {sorted(index)} over {len(units)} units built in {time.time() - t0:.0f}s; "
              f"{len(todo)} phrase-set questions", flush=True)
        with out.open("a", encoding="utf-8") as sink:
            for count, q in enumerate(todo, 1):
                phrases = answer_phrases(q)
                scores = {}
                if "random" in arms:
                    scores["random"] = np.random.default_rng(zlib.crc32(q["id"].encode())).random(len(units))
                if "bm25" in index:
                    scores["bm25"] = index["bm25"].scores(words(q["question"]))
                for name in ("dense", "cpc", "cpcq", "cpcq0"):
                    if name in index:
                        scores[name] = index[name].scores(q["question"])
                extra = {}
                if provence is not None:
                    start = time.perf_counter()
                    candidates = sorted(set().union(*(top_by_tokens(scores[s], units, max(budgets))
                                                      for s in ("bm25", "dense", "cpc"))))
                    try:
                        p = np.array(provence.score_units(provence_units(units, candidates), [q["question"]])[0])
                        full = np.full(len(units), -np.inf)
                        full[candidates] = p
                        scores["provence"] = full
                    except RuntimeError as caught:  # its rows record the KeyError below and are retried
                        print(f"  provence failed on {q['id']}: {type(caught).__name__}", flush=True)
                    extra["provence"] = {"shortlist_tokens": sum(units[i]["tokens"] for i in candidates),
                                         "answer_in_shortlist": phrase_share(render(units, metas, candidates), phrases) == 1.0,
                                         "provence_ms": round(1000 * (time.perf_counter() - start))}
                if "bm25" in index:
                    extra["bm25"] = {"bm25_distinctive_tokens": distinctive_tokens(index["bm25"], units,
                                                                                   words(q["question"])),
                                     "bm25_rare_tokens": distinctive_tokens(index["bm25"], units, words(q["question"]),
                                                                            share=0.001)}
                for arm in arms:
                    for budget in budgets:
                        if (q["id"], label(arm), budget) in done:
                            continue
                        row = {"question_id": q["id"], "domain": domain, "arm": label(arm), "budget": budget, "error": "",
                               **extra.get(arm, {})}
                        try:
                            kept = [i for i in pack(units, metas, scores[arm], budget) if np.isfinite(scores[arm][i])]
                            text = render(units, metas, kept)
                            share = phrase_share(text, phrases)
                            row.update(tokens=count_tokens(text), units_kept=len(kept),
                                       answer_in_context=share == 1.0, phrase_share=share)
                        except Exception as caught:  # recorded, and retried on the next run
                            row["error"] = f"{type(caught).__name__}: {caught}"[:500]
                        sink.write(json.dumps(row) + "\n")
                sink.flush()
                if count % 25 == 0:
                    print(f"  [{count}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
        del index
    summary(out)


if __name__ == "__main__":
    main()
