"""Archive growth on LongMemEval-V2 (always_on_evaluation.tex, "Retrieval scaling": vary distractor history while
holding the question and its available evidence fixed; report accuracy at each history size, reader tokens, median
and p95 query latency, storage, ingestion cost and units rescored).

History sizes, per question, all inside its own Medium haystack (387-500 trajectories) and in that haystack's order:
    core   the trajectories that are in both its Small haystack (100) and its Medium haystack (52-96 of them). The
           question's evidence is in both haystacks (each is built to answer it), so it is in the core;
    100, 200, 300
           the core plus distractors: the haystack's other trajectories in a seeded order (per question), the first
           ones up to that many trajectories in all (nested: each size holds the smaller ones);
    full   the whole Medium haystack.
Arms: bm25 and cpcq (the CPC-trained Qwen3-Embedding-4B, --cpcq-adapter/final), each built once over the domain's
Medium pool as in budget_sweep.py --tier medium (BM25's statistics are the pool's), then masked to each size.
Questions: phrase-set questions without a screenshot (the 225 of the Medium sweep).

Rows (--out/rows.jsonl): one per question, arm, size and budget, with the excerpt's units ("kept"), its tokens,
whether every answer phrase is in it, and query_ms. Arms are named "bm25|core" etc., so read.py --budgets reads
them as "bm25|core/16k". Query latency, per question and size: cpcq = embedding the question + scoring the size's
unit vectors (the matrix rows of its trajectories); bm25 = scoring with an index built over that size alone, on
--bm25-sample questions per domain (index build time recorded too: BM25's ingestion). Ingestion and storage per
size (--out/sizes.jsonl): units, unit tokens, cpcq vectors in float16 and the GPU seconds of encoding them at the
measured pool rate, BM25 postings.

    python -m integrations.lmev2.growth --units logs_lmev2/units --out logs_lmev2/growth --cpcq-adapter A
    python -m integrations.lmev2.growth --out logs_lmev2/growth --summary --answers logs_lmev2/growth/answers.jsonl
"""

import argparse
import gc
import json
import random
import time
import zlib
from collections import defaultdict
from pathlib import Path

import numpy as np

from integrations.amabench.data import count_tokens
from integrations.lmev2.budget_sweep import phrase_share
from integrations.lmev2.contexts import BM25, CPCIndex, answer_phrases, pack, words
from integrations.lmev2.data import load_haystack, load_haystacks, load_questions, load_units, render

SIZES = ("core", "100", "200", "300", "full")
ARMS = ("bm25", "cpcq")


def size_sets(stack: list[int], core: set[int], qid: str) -> dict[str, list[int]]:
    """Trajectory positions (pool) of each size, in the haystack's order."""
    rest = [t for t in stack if t not in core]
    random.Random(zlib.crc32(qid.encode())).shuffle(rest)
    out = {}
    for size in SIZES:
        if size == "core":
            chosen = set(core)
        elif size == "full":
            chosen = set(stack)
        else:
            chosen = set(core) | set(rest[:max(0, int(size) - len(core))])
        out[size] = [t for t in stack if t in chosen]
    return out


def quantile(values, q):
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def summary(out: Path, answers: Path | None, budget_read: int) -> None:
    from integrations.replay.score import bootstrap, mcnemar

    rows = [json.loads(line) for line in (out / "rows.jsonl").open(encoding="utf-8")]
    rows = [r for r in rows if not r["error"]]
    sizes = [json.loads(line) for line in (out / "sizes.jsonl").open(encoding="utf-8")]
    timing = ([json.loads(line) for line in (out / "bm25_timing.jsonl").open(encoding="utf-8")]
              if (out / "bm25_timing.jsonl").exists() else [])
    budgets = sorted({r["budget"] for r in rows})
    n_q = len({r["question_id"] for r in rows})
    print(f"LongMemEval-V2 archive growth: {n_q} phrase-set questions, each over nested subsets of its own Medium "
          f"haystack (core = trajectories in both its Small and Medium haystacks; then core + seeded distractors)")
    print("\nhistory size per question (median [min-max]): trajectories, units, unit tokens (cl100k)")
    for size in SIZES:
        cell = [s for s in sizes if s["size"] == size]
        if not cell:
            continue
        line = f"  {size:<5}"
        for field in ("trajectories", "units", "unit_tokens"):
            v = [s[field] for s in cell]
            line += f"  {field} {np.median(v):.0f} [{min(v)}-{max(v)}]"
        print(line)
    print("\nstorage and ingestion per question's archive (median): cpcq float16 vectors (MB) and encoding GPU s at "
          "the measured pool rate; bm25 postings (entries)")
    for size in SIZES:
        cell = [s for s in sizes if s["size"] == size]
        if cell:
            print(f"  {size:<5}  cpcq {np.median([s['cpcq_mb'] for s in cell]):8.0f} MB "
                  f"{np.median([s['cpcq_encode_s'] for s in cell]):8.0f} s   "
                  f"bm25 {np.median([s['bm25_postings'] for s in cell]):10.0f} postings")
    print("\nanswer in context (every phrase present), % of questions")
    print(f"{'arm|size':<12}" + "".join(f"{b:>8}" for b in budgets))
    cell = defaultdict(dict)
    for r in rows:
        cell[(r["arm"], r["budget"])][r["question_id"]] = r
    for arm in ARMS:
        for size in SIZES:
            name = f"{arm}|{size}"
            if any((name, b) in cell for b in budgets):
                print(f"{name:<12}" + "".join(
                    f"{100 * np.mean([r['answer_in_context'] for r in cell[(name, b)].values()]):8.1f}"
                    if (name, b) in cell else f"{'-':>8}" for b in budgets))
    print("\ncpcq vs bm25, answer in context (points, wins/losses, exact McNemar p)")
    for size in SIZES:
        parts = []
        for b in budgets:
            a, c = cell.get((f"cpcq|{size}", b), {}), cell.get((f"bm25|{size}", b), {})
            common = sorted(set(a) & set(c))
            if not common:
                continue
            w = sum(a[q]["answer_in_context"] and not c[q]["answer_in_context"] for q in common)
            lo = sum(c[q]["answer_in_context"] and not a[q]["answer_in_context"] for q in common)
            parts.append(f"{b // 1000}k {100 * (w - lo) / len(common):+.1f} ({w}/{lo}, p {mcnemar(w, lo):.3f})")
        if parts:
            print(f"  {size:<5} " + "  ".join(parts))
    print("\nquery latency, ms (median / p95 over questions)")
    for size in SIZES:
        cq = [r["query_ms"] for r in rows if r["arm"] == f"cpcq|{size}" and r["budget"] == budgets[0]]
        bm = [t["query_ms"] for t in timing if t["size"] == size]
        build = [t["build_s"] for t in timing if t["size"] == size]
        if cq:
            line = f"  {size:<5}  cpcq {quantile(cq, 0.5):7.0f} / {quantile(cq, 0.95):7.0f}"
            if bm:
                line += (f"   bm25 {quantile(bm, 0.5):7.0f} / {quantile(bm, 0.95):7.0f} (n {len(bm)}; index build "
                         f"median {np.median(build):.1f} s)")
            print(line)
    if answers is None or not answers.exists():
        return
    got = [json.loads(line) for line in answers.open(encoding="utf-8")]
    got = [r for r in got if not r["error"] and r.get("judged")]
    correct = {(r["question_id"], r["arm"]): bool(r["correct"]) for r in got}
    tokens = defaultdict(list)
    for r in got:
        tokens[r["arm"]].append(r["prompt_tokens"])
    suffix = f"/{budget_read // 1000}k"
    for scope in ("all", "web", "enterprise"):
        keep = {r["question_id"] for r in got if scope == "all" or r["domain"] == scope}
        print(f"\n=== reader accuracy (Qwen3.5-9B), {scope}, memory budget {budget_read} ===")
        print(f"{'size':<6} {'n':>4} {'bm25':>6} {'cpcq':>6} {'diff':>7} {'95% CI':>17} {'w/l':>8} {'p':>6} "
              f"{'prompt tok bm25/cpcq':>21}")
        for size in SIZES:
            a, c = f"cpcq|{size}{suffix}", f"bm25|{size}{suffix}"
            common = sorted(q for q in keep if (q, a) in correct and (q, c) in correct)
            if not common:
                continue
            d = [int(correct[(q, a)]) - int(correct[(q, c)]) for q in common]
            lo, hi = bootstrap(d, 10000)
            w, l = d.count(1), d.count(-1)
            print(f"{size:<6} {len(common):>4} {100 * np.mean([correct[(q, c)] for q in common]):6.1f} "
                  f"{100 * np.mean([correct[(q, a)] for q in common]):6.1f} {100 * np.mean(d):+7.1f} "
                  f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}] {w:>3}/{l:<3} {mcnemar(w, l):6.3f} "
                  f"{np.mean(tokens[c]):10.0f}/{np.mean(tokens[a]):.0f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--units", default="logs_lmev2/units")
    parser.add_argument("--out", default="logs_lmev2/growth")
    parser.add_argument("--budgets", default="4000,8000,16000,32000,64000")
    parser.add_argument("--domains", default="web,enterprise")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions of each domain")
    parser.add_argument("--cpcq-base", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--cpcq-adapter", default="logs_lmev2/budget/cpctrain/qwen3-emb-4b")
    parser.add_argument("--cpcq-cache", default=None)
    parser.add_argument("--bm25-sample", type=int, default=10, help="questions per domain for BM25 latency")
    parser.add_argument("--summary", action="store_true")
    parser.add_argument("--answers", default=None)
    parser.add_argument("--read-budget", type=int, default=16000)
    args = parser.parse_args()

    out = Path(args.out)
    if args.summary:
        summary(out, Path(args.answers) if args.answers else None, args.read_budget)
        return
    out.mkdir(parents=True, exist_ok=True)
    budgets = [int(b) for b in args.budgets.split(",")]
    questions = load_questions(Path(args.data))
    small = load_haystack(Path(args.data), "small")
    rows_path, sizes_path, timing_path = out / "rows.jsonl", out / "sizes.jsonl", out / "bm25_timing.jsonl"
    done = set()
    if rows_path.exists():
        done = {(r["question_id"], r["arm"], r["budget"]) for r in map(json.loads, rows_path.open(encoding="utf-8"))
                if not r["error"]}
    sized = {(s["question_id"], s["size"]) for s in map(json.loads, sizes_path.open(encoding="utf-8"))} \
        if sizes_path.exists() else set()
    timed = {(t["question_id"], t["size"]) for t in map(json.loads, timing_path.open(encoding="utf-8"))} \
        if timing_path.exists() else set()

    for domain in args.domains.split(","):
        units, metas = load_units(Path(args.units), domain, "medium")
        stacks = load_haystacks(Path(args.units), domain, "medium")
        position = {m["id"]: i for i, m in enumerate(metas)}
        unit_t = np.array([u["t"] for u in units])
        start = np.searchsorted(unit_t, np.arange(len(metas)), side="left")
        end = np.searchsorted(unit_t, np.arange(len(metas)), side="right")
        unit_tokens = np.array([u["tokens"] for u in units])
        items = sorted((q for q in questions.values() if q["domain"] == domain and not q.get("image")
                        and answer_phrases(q) and q["id"] in stacks), key=lambda q: q["id"])
        if args.limit:
            items = items[:args.limit]
        plans = {}
        for q in items:
            core = {position[t] for t in small[q["id"]] if t in position} & set(stacks[q["id"]])
            plans[q["id"]] = size_sets(stacks[q["id"]], core, q["id"])
        todo = [q for q in items if any((q["id"], f"{a}|{s}", b) not in done for a in ARMS for s in SIZES
                                        for b in budgets)]
        print(f"{domain}: {len(items)} questions, {len(todo)} to do; core sizes median "
              f"{np.median([len(plans[q['id']]['core']) for q in items]):.0f}", flush=True)

        # BM25 latency and build time over each size alone, on a sample of questions
        sample = [q for q in items[:args.bm25_sample]]
        for q in sample:
            for size in SIZES:
                if (q["id"], size) in timed:
                    continue
                ids = np.concatenate([np.arange(start[t], end[t]) for t in plans[q["id"]][size]])
                t0 = time.perf_counter()
                index = BM25([words(units[i]["text"]) for i in ids])
                build = time.perf_counter() - t0
                t0 = time.perf_counter()
                index.scores(words(q["question"]))
                query_ms = 1000 * (time.perf_counter() - t0)
                with timing_path.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps({"question_id": q["id"], "domain": domain, "size": size, "units": len(ids),
                                           "build_s": round(build, 2), "query_ms": round(query_ms, 1)}) + "\n")
                del index
                gc.collect()
            print(f"{domain}: bm25 timing {q['id']} done", flush=True)
        if not todo:
            continue

        t0 = time.time()
        bm25 = BM25([words(u["text"]) for u in units])
        bm25_scores = [bm25.scores(words(q["question"])) for q in todo]
        postings_per_unit = np.array([len(set(words(u["text"]))) for u in units])
        del bm25
        gc.collect()
        print(f"{domain}: bm25 over {len(units)} pool units in {time.time() - t0:.0f}s", flush=True)

        from integrations.cpctrain.train import local_path

        base = local_path(args.cpcq_base, args.cpcq_cache)
        t0 = time.time()
        cpcq = CPCIndex(units, base_model=base, tokenizer_id=base, half=True,
                        lora_id=str(Path(args.cpcq_adapter) / "final"))
        encode_s = time.time() - t0
        rate = unit_tokens.sum() / encode_s  # unit tokens encoded per GPU second
        dim = cpcq.matrix.shape[1]
        print(f"{domain}: cpcq encoded {len(units)} pool units ({unit_tokens.sum()} tokens) in {encode_s:.0f}s", flush=True)
        with (out / "index.jsonl").open("a", encoding="utf-8") as sink:
            sink.write(json.dumps({"domain": domain, "units": len(units), "unit_tokens": int(unit_tokens.sum()),
                                   "cpcq_encode_s": round(encode_s, 1), "dim": int(dim)}) + "\n")

        t0 = time.time()
        for count, q in enumerate(todo, 1):
            phrases = answer_phrases(q)
            order = {t: i for i, t in enumerate(stacks[q["id"]])}
            tq = time.perf_counter()
            query = cpcq.cpc.embed_query(q["question"]).to(cpcq.torch.float32).cpu()
            embed_ms = 1000 * (time.perf_counter() - tq)
            full_cpcq = cpcq.scores(q["question"])
            for size in SIZES:
                trajs = plans[q["id"]][size]
                ids = np.concatenate([np.arange(start[t], end[t]) for t in trajs])
                tq = time.perf_counter()
                for block in range(0, len(ids), 1 << 18):  # the size's vectors only
                    chunk = cpcq.torch.from_numpy(ids[block:block + (1 << 18)])
                    (cpcq.matrix[chunk].float() @ query).numpy()
                cpcq_ms = embed_ms + 1000 * (time.perf_counter() - tq)
                if (q["id"], size) not in sized:
                    record = {"question_id": q["id"], "domain": domain, "size": size, "trajectories": len(trajs),
                              "units": int(len(ids)), "unit_tokens": int(unit_tokens[ids].sum()),
                              "cpcq_mb": round(len(ids) * dim * 2 / 2 ** 20, 1),
                              "cpcq_encode_s": round(float(unit_tokens[ids].sum() / rate), 1),
                              "bm25_postings": int(postings_per_unit[ids].sum())}
                    with sizes_path.open("a", encoding="utf-8") as sink:
                        sink.write(json.dumps(record) + "\n")
                inside = np.zeros(len(units), dtype=bool)
                inside[ids] = True
                with rows_path.open("a", encoding="utf-8") as sink:
                    for arm, scores, ms in (("bm25", bm25_scores[count - 1], None), ("cpcq", full_cpcq, cpcq_ms)):
                        masked = np.where(inside, scores, -np.inf)
                        for budget in budgets:
                            name = f"{arm}|{size}"
                            if (q["id"], name, budget) in done:
                                continue
                            row = {"question_id": q["id"], "domain": domain, "arm": name, "size": size,
                                   "budget": budget, "trajectories": len(trajs), "error": "",
                                   "query_ms": None if ms is None else round(ms, 1)}
                            try:
                                kept = [i for i in pack(units, metas, masked, budget) if np.isfinite(masked[i])]
                                kept.sort(key=lambda i: (order[units[i]["t"]], i))
                                text = render(units, metas, kept)
                                share = phrase_share(text, phrases)
                                row.update(tokens=count_tokens(text), units_kept=len(kept),
                                           answer_in_context=share == 1.0, phrase_share=share, kept=kept)
                            except Exception as caught:
                                row["error"] = f"{type(caught).__name__}: {caught}"[:500]
                            sink.write(json.dumps(row) + "\n")
            if count % 25 == 0:
                print(f"  [{count}/{len(todo)}] {time.time() - t0:.0f}s", flush=True)
        del cpcq, bm25_scores
        gc.collect()
        import torch

        torch.cuda.empty_cache()
    summary(out, None, 16000)


if __name__ == "__main__":
    main()
