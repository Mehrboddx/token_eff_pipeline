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
    provence-A+B                Provence on the union of the top units of the named rankers (e.g.
                                provence-bm25+dense+cpcq); its rows are named with the rankers' row names

Each ranker scores every question, then leaves the GPU before the next one loads (Provence loads last). Rows keep
the excerpt's unit ids ("kept"), so the reader (read.py --by-budget) can answer from them.

--tier medium: the units are the domain's pool (data.py), each ranker is built once over it (BM25's statistics are
the pool's), and each question ranks only the units of its own haystack; its kept units are stored in haystack
order, so the reader sees trajectories in that order. CPC's unit vectors are kept in float16 there.

    python -m integrations.lmev2.budget_sweep --units logs_lmev2/units --out logs_lmev2/budget/rows.jsonl
    python -m integrations.lmev2.budget_sweep --out logs_lmev2/budget/rows.jsonl --summary
    python -m integrations.lmev2.budget_sweep --out a.jsonl,b.jsonl --summary    (rows of both files)
"""

import argparse
import gc
import json
import math
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from integrations.amabench.data import count_tokens
from integrations.lmev2.contexts import BM25, CPCIndex, DenseIndex, answer_phrases, pack, words
from integrations.lmev2.data import load_haystacks, load_questions, load_units, render

ARMS = ("random", "bm25", "dense", "cpc", "cpcq0", "cpcq", "provence")
RANKERS = ("bm25", "dense", "cpc", "cpcq", "cpcq0")
SHORTLIST = ("bm25", "dense", "cpc")  # the plain provence arm's


def sources(arm: str) -> tuple[str, ...]:
    """The rankers whose top units form a Provence arm's shortlist (none for other arms)."""
    if arm == "provence":
        return SHORTLIST
    if arm.startswith("provence-"):
        names = tuple(arm.split("-", 1)[1].split("+"))
        unknown = set(names) - set(RANKERS)
        if unknown or not names:
            raise ValueError(f"{arm}: shortlist rankers must be among {RANKERS}")
        return names
    return ()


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


def summary(paths: str, pairs: str = "") -> None:
    cell = defaultdict(dict)  # (arm, budget) -> question -> row; a later file's row replaces an earlier one
    for path in paths.split(","):
        for r in map(json.loads, Path(path).open(encoding="utf-8")):
            if not r["error"]:
                cell[(r["arm"], r["budget"])][r["question_id"]] = r
    arms = [a for a in ARMS if any(k[0] == a for k in cell)] + sorted({k[0] for k in cell} - set(ARMS))
    budgets = sorted({k[1] for k in cell})
    n = len(next(iter(cell.values()))) if cell else 0
    width = max([10] + [len(a) + 2 for a in arms])
    print(f"answer in context (every phrase present), % of phrase-set questions; n = {n} per cell")
    print(f"{'arm':<{width}}" + "".join(f"{b:>9}" for b in budgets))
    for arm in arms:
        print(f"{arm:<{width}}" + "".join(f"{100 * np.mean([r['answer_in_context'] for r in cell[(arm, b)].values()]):9.1f}"
                                          if (arm, b) in cell else f"{'-':>9}" for b in budgets))
    print("\nshare of answer phrases present, mean %")
    print(f"{'arm':<{width}}" + "".join(f"{b:>9}" for b in budgets))
    for arm in arms:
        print(f"{arm:<{width}}" + "".join(f"{100 * np.mean([r['phrase_share'] for r in cell[(arm, b)].values()]):9.1f}"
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
    for arm in arms:
        if not arm.startswith("provence"):
            continue
        shortlist = [r for b in budgets[:1] for r in cell.get((arm, b), {}).values()]
        if shortlist:
            print(f"{arm} shortlist: answer in it {100 * np.mean([r['answer_in_shortlist'] for r in shortlist]):.1f}%, "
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
    parser.add_argument("--summary", action="store_true", help="print the summary of --out (a comma list) and stop")
    parser.add_argument("--pairs", default="", help="extra paired comparisons for --summary, as arm:ref,arm:ref")
    args = parser.parse_args()

    if args.summary:
        summary(args.out, args.pairs)
        return
    out = Path(args.out)
    arms = args.arms.split(",")
    budgets = [int(b) for b in args.budgets.split(",")]

    def label(arm: str) -> str:  # the arm name its rows carry
        if arm in ("dense", "cpcq", "cpcq0"):
            return arm + args.tag
        if arm == "provence" and not args.tag:
            return arm
        if sources(arm):
            return "provence-" + "+".join(label(s) for s in sources(arm))
        return arm

    questions = load_questions(Path(args.data))
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["question_id"], r["arm"], r["budget"]) for r in map(json.loads, out.open(encoding="utf-8"))
                if not r["error"]}
    provence = None
    if any(sources(a) for a in arms):
        from core.provence import ProvenceCompressor
        from integrations.lmev2.rerank import provence_units, top_by_tokens

        provence = ProvenceCompressor()
    for domain in args.domains.split(","):
        units, metas = load_units(Path(args.units), domain, args.tier)
        stacks = load_haystacks(Path(args.units), domain, args.tier)
        unit_t = np.array([u["t"] for u in units]) if stacks else None
        items = sorted((q for q in questions.values() if q["domain"] == domain and not q.get("image")
                        and answer_phrases(q) and (stacks is None or q["id"] in stacks)), key=lambda q: q["id"])
        if args.limit:
            items = items[:args.limit]
        todo = [q for q in items if any((q["id"], label(a), b) not in done for a in arms for b in budgets)]
        if not todo:
            continue
        need = [r for r in RANKERS if r in arms or any(r in sources(a) for a in arms)]
        ranked = {}  # ranker -> one score array per question of todo
        for name in need:  # one model on the GPU at a time
            t0 = time.time()
            if name == "bm25":
                index = BM25([words(u["text"]) for u in units])
                ranked[name] = [index.scores(words(q["question"])) for q in todo]
                keywords = [(distinctive_tokens(index, units, words(q["question"])),
                             distinctive_tokens(index, units, words(q["question"]), share=0.001)) for q in todo]
            else:
                from integrations.cpctrain.train import local_path

                if name == "dense":
                    index = (DenseIndex(units, model=local_path(args.dense_base, args.cpcq_cache)) if args.dense_base
                             else DenseIndex(units))
                elif name == "cpc":
                    index = CPCIndex(units)
                else:
                    base = local_path(args.cpcq_base, args.cpcq_cache)
                    index = CPCIndex(units, base_model=base, tokenizer_id=base, half=stacks is not None,
                                     lora_id=str(Path(args.cpcq_adapter) / ("final" if name == "cpcq" else "step0")))
                ranked[name] = [index.scores(q["question"]) for q in todo]
            del index
            gc.collect()
            if name != "bm25":
                import torch

                torch.cuda.empty_cache()
            print(f"{domain}: {label(name)} ranked {len(todo)} phrase-set questions over {len(units)} units "
                  f"in {time.time() - t0:.0f}s", flush=True)
        t0 = time.time()
        with out.open("a", encoding="utf-8") as sink:
            for count, q in enumerate(todo, 1):
                phrases = answer_phrases(q)
                scores = {name: ranked[name][count - 1] for name in ranked}
                if "random" in arms:
                    scores["random"] = np.random.default_rng(zlib.crc32(q["id"].encode())).random(len(units))
                if stacks:  # Medium: only this question's haystack
                    inside = np.isin(unit_t, stacks[q["id"]])
                    scores = {name: np.where(inside, s, -np.inf) for name, s in scores.items()}
                    order = {t: i for i, t in enumerate(stacks[q["id"]])}
                extra = {}
                for arm in arms:
                    if not sources(arm) or all((q["id"], label(arm), b) in done for b in budgets):
                        continue
                    start = time.perf_counter()
                    candidates = sorted(set().union(*(top_by_tokens(scores[s], units, max(budgets))
                                                      for s in sources(arm))))
                    try:
                        p = np.array(provence.score_units(provence_units(units, candidates), [q["question"]])[0])
                        full = np.full(len(units), -np.inf)
                        full[candidates] = p
                        scores[arm] = full
                    except RuntimeError as caught:  # its rows record the KeyError below and are retried
                        print(f"  {label(arm)} failed on {q['id']}: {type(caught).__name__}", flush=True)
                    extra[arm] = {"shortlist_tokens": sum(units[i]["tokens"] for i in candidates),
                                  "answer_in_shortlist": phrase_share(render(units, metas, candidates), phrases) == 1.0,
                                  "provence_ms": round(1000 * (time.perf_counter() - start))}
                if "bm25" in ranked:
                    extra["bm25"] = {"bm25_distinctive_tokens": keywords[count - 1][0],
                                     "bm25_rare_tokens": keywords[count - 1][1]}
                for arm in arms:
                    for budget in budgets:
                        if (q["id"], label(arm), budget) in done:
                            continue
                        row = {"question_id": q["id"], "domain": domain, "arm": label(arm), "budget": budget, "error": "",
                               **extra.get(arm, {})}
                        try:
                            kept = [i for i in pack(units, metas, scores[arm], budget) if np.isfinite(scores[arm][i])]
                            if stacks:
                                kept.sort(key=lambda i: (order[units[i]["t"]], i))
                            text = render(units, metas, kept)
                            share = phrase_share(text, phrases)
                            row.update(tokens=count_tokens(text), units_kept=len(kept),
                                       answer_in_context=share == 1.0, phrase_share=share, kept=kept)
                        except Exception as caught:  # recorded, and retried on the next run
                            row["error"] = f"{type(caught).__name__}: {caught}"[:500]
                        sink.write(json.dumps(row) + "\n")
                sink.flush()
                if count % 25 == 0:
                    print(f"  [{count}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
        del ranked
    summary(args.out)


if __name__ == "__main__":
    main()
