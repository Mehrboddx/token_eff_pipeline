"""Summary of the five Gemini answer repeats (scripts/rep5_gemini.sh), with each benchmark's own scoring where it
needs no other model:
- LoCoMo: the official token F1 (eval/locomo_f1.py);
- LongMemEval-V2: the official deterministic functions (read.py --rescore); judged types are left out;
- project replay: the deterministic checker (integrations/replay/score.py outcomes), pair correct = both sides;
- LongMemEval-S and AMA-Bench: answers only (their official judges, GPT-4o and Qwen3-32B / GPT-5.4, are not
  connected); LongMemEval-S answers are also written as hypothesis files for the official evaluate_qa.py.

Per arm: the score of each repeat, their mean and SD. Per comparison: the difference in each repeat, and a 95%
bootstrap interval over questions (pairs for replay) on the scores averaged over the repeats.

    python -m analysis.rep5_summary --root logs_rep
"""

import argparse
import json
import random
import re
import statistics
from collections import defaultdict
from pathlib import Path

LOCOMO_ARMS = {"cpc-mem": "locomo_cpc-mistral_b4000_t0", "original-cpc": "locomo_cpc-mistral_b4000_paper_t0"}


def rows(path):
    return [json.loads(line) for line in open(path, encoding="utf-8") if line.strip()]


def results(path):
    """question_id -> the last result record of an eval.longmemeval answer log."""
    out = {}
    for r in rows(path):
        if r.get("event") == "result":
            out[r["question_id"]] = r
    return out


def rep_of(path):
    match = re.search(r"_r(\d+)(?:\.jsonl)?$", Path(path).stem)
    return int(match.group(1)) if match else None


def mean_sd(values):
    values = list(values)
    if not values:
        return "-"
    sd = statistics.stdev(values) if len(values) > 1 else 0.0
    return f"{statistics.mean(values):5.1f} ± {sd:3.1f}"


def boot(diffs, rounds=10000, seed=0):
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(statistics.mean(rng.choices(diffs, k=n)) for _ in range(rounds))
    return means[int(0.025 * rounds)], means[int(0.975 * rounds) - 1]


def report(title, scores, comparisons, unit="questions"):
    """scores: arm -> rep -> {item: value in [0, 1]}."""
    print(f"\n## {title}")
    for arm, reps in scores.items():
        values = [100 * statistics.mean(v.values()) for _, v in sorted(reps.items()) if v]
        print(f"  {arm:<16} n={max((len(v) for v in reps.values()), default=0):>5}  reps={len(values)}  "
              f"{mean_sd(values)}   [" + ", ".join(f"{x:.1f}" for x in values) + "]")
    for a, b in comparisons:
        if a not in scores or b not in scores:
            continue
        reps = sorted(set(scores[a]) & set(scores[b]))
        per_rep = []
        for rep in reps:
            common = set(scores[a][rep]) & set(scores[b][rep])
            if common:
                per_rep.append(100 * statistics.mean(scores[a][rep][q] - scores[b][rep][q] for q in common))
        items = set.intersection(*(set(scores[a][r]) & set(scores[b][r]) for r in reps)) if reps else set()
        if not items:
            continue
        avg = [statistics.mean(scores[a][r][q] - scores[b][r][q] for r in reps) for q in sorted(items)]
        lo, hi = boot(avg)
        print(f"  {a} − {b}: per rep [" + ", ".join(f"{x:+.1f}" for x in per_rep) + f"], mean {mean_sd(per_rep)}; "
              f"averaged over reps {100 * statistics.mean(avg):+.1f} [{100 * lo:+.1f}, {100 * hi:+.1f}] "
              f"({len(items)} {unit})")


def locomo(root):
    from eval.locomo_f1 import NAME_TO_CATEGORY, score
    scores = defaultdict(dict)
    for path in sorted((root / "locomo" / "gemini_runs").glob("*.jsonl")):
        rep = rep_of(path)
        name = re.sub(r"^eval_longmemeval_run\d+_compress_|_r\d+$", "", path.stem)
        for arm, stem in LOCOMO_ARMS.items():
            if name == stem:
                res = results(path)
                scores[arm][rep] = {q: score(r["question_type"], r.get("predicted") or "", r["reference"])
                                    for q, r in res.items() if r.get("question_type") in NAME_TO_CATEGORY
                                    and not str(r.get("predicted", "")).startswith("[ERROR")}
    report("LoCoMo: official token F1 (%), Gemini 2.5 Flash reader, 4k", scores, [("cpc-mem", "original-cpc")])


def lmev2(root):
    scores = defaultdict(dict)
    for path in sorted((root / "lmev2").glob("answers_r*.jsonl")):
        rep = rep_of(path)
        by_arm = defaultdict(dict)
        for r in rows(path):
            if not r["error"] and r.get("judged"):
                by_arm[r["arm"]][r["question_id"]] = 1.0 if r["correct"] else 0.0
        for arm, values in by_arm.items():
            scores[arm][rep] = values
    report("LongMemEval-V2 Small: official deterministic scoring (%), Gemini 3.5 Flash-Lite reader, 16k memory",
           dict(sorted(scores.items())), [("cpcq@4b/16k", "bm25/16k"), ("arbr/16k", "cpcq@4b/16k"),
                                          ("arbr/16k", "bm25/16k")])


def replay(root):
    scores = defaultdict(dict)
    for path in sorted((root / "replay").glob("outcomes_r*.jsonl")):
        rep = rep_of(path)
        sides = defaultdict(dict)
        for r in rows(path):
            sides[(r["arm"], r["size"], r["pair_id"])][r["side"]] = r["outcome"] == "correct"
        by_arm = defaultdict(dict)
        for (arm, size, pair), s in sides.items():
            if len(s) == 2:
                by_arm[f"{arm}/{size // 1000}k"][pair] = 1.0 if all(s.values()) else 0.0
        for arm, values in by_arm.items():
            scores[arm][rep] = values
    report("Project replay: pair correct (%), Gemini 3.5 Flash-Lite actor, 64k history", dict(sorted(scores.items())),
           [("cpcq4b/64k", "bm25/64k"), ("provence/64k", "bm25/64k"), ("provence/64k", "cpcq4b/64k")], unit="pairs")


def answers_only(root):
    print("\n## LongMemEval-S (Gemini 2.5 Flash, 4k): answers written, official GPT-4o judge not connected")
    hyp = root / "lmes" / "hypotheses"
    hyp.mkdir(parents=True, exist_ok=True)
    for path in sorted((root / "lmes" / "gemini_runs").glob("*.jsonl")):
        res = results(path)
        errors = sum(str(r.get("predicted", "")).startswith("[ERROR") for r in res.values())
        print(f"  {path.name}: {len(res)} answers, {errors} errors")
        with (hyp / path.name).open("w", encoding="utf-8") as sink:  # evaluate_qa.py's input format
            for q, r in res.items():
                sink.write(json.dumps({"question_id": q, "hypothesis": r.get("predicted", "")}, ensure_ascii=False) + "\n")
    print("\n## AMA-Bench held-out (Gemini 3.5 Flash-Lite): answers written, official judge not connected")
    for path in sorted((root / "ama").glob("answers_r*.jsonl")):
        count = defaultdict(lambda: [0, 0])
        for r in rows(path):
            count[r["condition"]][0] += 1
            count[r["condition"]][1] += bool(r["error"])
        print(f"  {path.name}: " + ", ".join(f"{c} {n} ({e} errors)" for c, (n, e) in sorted(count.items())))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--root", default="logs_rep")
    root = Path(parser.parse_args().root)
    print("Scores per arm: each repeat, mean ± SD. Differences in points.")
    for part in (locomo, lmev2, replay, answers_only):
        try:
            part(root)
        except Exception as caught:  # one missing part should not hide the others
            print(f"\n## {part.__name__}: not summarised ({type(caught).__name__}: {caught})")


if __name__ == "__main__":
    main()
