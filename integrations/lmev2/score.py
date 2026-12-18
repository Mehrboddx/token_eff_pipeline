"""Accuracy per arm on the deterministically scored questions, by question type, paired against a baseline.

Pairs are questions (each arm answers the same ones). Within a domain of LongMemEval-V2 Small all questions share
one haystack, so the interval treats questions as the independent units; it is a bootstrap over questions with
the exact McNemar p. Also: memory tokens, reader prompt tokens, query time (median and p95), the ingestion time
of each arm's index, and how often every answer phrase is in the context (phrase-set questions only).

    python -m integrations.lmev2.score --contexts logs_lmev2/contexts.jsonl --answers logs_lmev2/answers.jsonl

Answers to budget sweep rows (read.py --budgets, arms named arm/16k): --by-budget pairs each arm against the
baseline at the same budget; --pairs arm:ref,... adds comparisons (names without the budget).
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from integrations.replay.score import bootstrap, mcnemar

ORDER = ("none", "random", "bm25", "dense", "cpc", "provence", "cpc_fusion", "dense_fusion")


def pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def quantile(values: list[float], q: float) -> float:
    values = sorted(values)
    return values[min(len(values) - 1, int(q * len(values)))] if values else float("nan")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--contexts", default="logs_lmev2/contexts.jsonl")
    parser.add_argument("--answers", default="logs_lmev2/answers.jsonl")
    parser.add_argument("--baseline", default="bm25")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--by-budget", action="store_true", help="answers to budget sweep rows (arm/16k)")
    parser.add_argument("--pairs", default="", help="extra comparisons, arm:ref,...")
    args = parser.parse_args()

    def name(r: dict) -> str:
        return f"{r['arm']}/{r['budget'] // 1000}k" if args.by_budget else r["arm"]

    contexts = {(r["question_id"], name(r)): r
                for r in map(json.loads, Path(args.contexts).open(encoding="utf-8")) if not r["error"]}
    answers = [r for r in map(json.loads, Path(args.answers).open(encoding="utf-8")) if not r["error"]]
    index_path = Path(args.contexts).parent / "index.jsonl"
    builds = [json.loads(line) for line in index_path.open(encoding="utf-8")] if index_path.exists() else []
    correct = {(r["question_id"], r["arm"]): r["correct"] for r in answers if r.get("judged")}
    arms = [a for a in ORDER if any(arm == a for _, arm in correct)] + sorted({a for _, a in correct} - set(ORDER))

    for scope in ("all", "web", "enterprise"):
        rows = [r for r in answers if r.get("judged") and (scope == "all" or r["domain"] == scope)]
        if not rows:
            continue
        budget = "in the arm names" if args.by_budget else f"{next(iter(contexts.values()))['budget']}"
        width = max([8] + [len(a) for a in arms])
        print(f"\n=== {scope}: deterministically scored questions; memory budget {budget} cl100k tokens ===")
        print(f"{'arm':<{width}} {'n':>4} {'acc':>6} {'answer in ctx':>13} {'mem tok':>7} {'prompt':>7} {'q ms p50':>8} {'p95':>7}")
        for arm in arms:
            cell = [r for r in rows if r["arm"] == arm]
            if not cell:
                continue
            ctx = [contexts.get((r["question_id"], arm), {}) for r in cell]
            present = [c.get("answer_in_context") for c in ctx if c.get("answer_in_context") is not None]
            ms = [c["query_ms"] for c in ctx if c.get("query_ms") is not None]
            print(f"{arm:<{width}} {len(cell):>4} {pct(sum(r['correct'] for r in cell) / len(cell)):>6} "
                  f"{pct(sum(present) / len(present)) if present else '    -':>13} "
                  f"{sum(r['memory_tokens'] for r in cell) / len(cell):>7.0f} "
                  f"{sum(r['prompt_tokens'] for r in cell) / len(cell):>7.0f} "
                  f"{quantile(ms, 0.5):>8.0f} {quantile(ms, 0.95):>7.0f}")
        questions = {r["question_id"] for r in rows}

        def suffix(arm: str) -> str:
            return "/" + arm.rsplit("/", 1)[1] if args.by_budget else ""

        comparisons = [(arm, args.baseline + suffix(arm)) for arm in arms if arm != args.baseline + suffix(arm)]
        for pair in filter(None, args.pairs.split(",")):
            left, right = pair.split(":")
            comparisons += [(arm, right + suffix(arm)) for arm in arms if arm == left + suffix(arm)]
        print(f"paired against {args.baseline} unless named (points, 95% bootstrap CI, exact McNemar p):")
        for arm, ref in comparisons:
            common = sorted(q for q in questions if (q, arm) in correct and (q, ref) in correct)
            if not common:
                continue
            diffs = [int(correct[(q, arm)]) - int(correct[(q, ref)]) for q in common]
            lo, hi = bootstrap(diffs, args.resamples)
            b, c = diffs.count(1), diffs.count(-1)
            title = arm if ref == args.baseline + suffix(arm) else f"{arm} vs {ref}"
            print(f"  {title:<{width}} n {len(common):>4}  {100 * sum(diffs) / len(common):+6.1f}  "
                  f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}]  wins {b:>3} losses {c:>3}  p {mcnemar(b, c):.3f}")
        by_type = defaultdict(lambda: defaultdict(list))
        for r in rows:
            by_type[r["question_type"]][r["arm"]].append(r["correct"])
        print("by question type (accuracy, n):")
        for qtype in sorted(by_type):
            cells = " ".join(f"{arm} {pct(sum(v) / len(v))} ({len(v)})" for arm in arms
                             if (v := by_type[qtype].get(arm)))
            print(f"  {qtype:<22} {cells}")
    unjudged = sum(1 for r in answers if not r.get("judged"))
    print(f"\n{unjudged} answers to LLM-judged questions (abstention, gotchas) stored, not scored here")
    if builds:
        print("\nindex build (ingestion) per domain and arm:")
        for b in builds:
            print(f"  {b['domain']:<10} {b['arm']:<7} {b['units']:>8} units {b['unit_tokens']:>10} tokens "
                  f"{b['build_seconds']:>8.1f}s")


if __name__ == "__main__":
    main()
