"""CPC as a tool-output pruner on the Squeez benchmark (Kovacs, arXiv 2604.04979; data and code Apache-2.0).

Each example is a focused query plus one raw tool output (SWE-bench repositories and synthetic tool types); the gold
is the set of lines the agent needs next. Every ranker here keeps the same number of lines as the paper's heuristic
baselines, max(1, int(lines * 0.10)), shown in their original order, and is scored with the paper's own metrics
(squeez/training/evaluate.py: set overlap of lines, one-to-one fuzzy line matching at >= 0.5, macro mean over
examples; an empty gold set counts as a negative, which a fixed 10% cut always gets wrong). As in their baseline
script, predicted lines are stripped and gold lines are not, which reproduces their Table 4 baselines exactly (BM25
P .128 R .217, first-N .074/.144, last-N .050/.050, random .074/.101); fuzzy F1 is the same either way. The strict
metrics with stripped gold lines are reported too (recall_stripped).

    random, first_n, last_n, bm25   the paper's heuristic baselines (scripts/evaluate_baselines.py), reimplemented
    cpc_fusion                      the compressor service as used everywhere else: CPC-Mistral + Provence (W 0.25)
    cpc_only, provence_only         the same service with Provence weight 0 / 1
    hybrid                          the fusion plus BM25 (lexical weight 0.5, as RepoBench's hybrid_handoff)

A line's score is the best score of its units (a line holding several sentences is several units). Also reported:
recall when each ranker keeps exactly as many lines as the gold set (ranking quality without the length choice).

    python -m integrations.squeez.run --url http://127.0.0.1:8765 --out logs_squeez
"""

import argparse
import json
import math
import random
import statistics
import time
import urllib.request
from pathlib import Path

DATASET = "KRLabsOrg/tool-output-extraction-swebench"
RATIO = 0.10
SERVICE_ARMS = {"cpc_fusion": {}, "cpc_only": {"provence_weight": 0.0}, "provence_only": {"provence_weight": 1.0},
                "hybrid": {"lexical_weight": 0.5}}
HEURISTIC_ARMS = ("random", "first_n", "last_n", "bm25")


# --- the paper's metrics (squeez/training/evaluate.py) ---------------------------------------------------------

def span_metrics(predicted: list[str], reference: list[str]) -> dict:
    pred, ref = set(predicted), set(reference)
    if not ref and not pred:
        return {"precision": 1.0, "recall": 1.0, "f1": 1.0, "exact_match": 1.0}
    if not ref or not pred:
        return {"precision": 0.0, "recall": 0.0, "f1": 0.0, "exact_match": 0.0}
    tp = len(pred & ref)
    precision, recall = tp / len(pred), tp / len(ref)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"precision": precision, "recall": recall, "f1": f1, "exact_match": float(pred == ref)}


def line_overlap(a: str, b: str) -> float:
    if not a or not b:
        return 0.0
    if a == b:
        return 1.0
    if a in b or b in a:
        return min(len(a), len(b)) / max(len(a), len(b))
    grams_a = {a[i:i + 2] for i in range(len(a) - 1)} if len(a) > 1 else {a}
    grams_b = {b[i:i + 2] for i in range(len(b) - 1)} if len(b) > 1 else {b}
    overlap = len(grams_a & grams_b)
    if not overlap:
        return 0.0
    precision, recall = overlap / len(grams_a), overlap / len(grams_b)
    return 2 * precision * recall / (precision + recall)


def fuzzy_metrics(predicted: list[str], reference: list[str], threshold: float = 0.5) -> dict:
    if not reference and not predicted:
        return {"fuzzy_precision": 1.0, "fuzzy_recall": 1.0, "fuzzy_f1": 1.0}
    if not reference or not predicted:
        return {"fuzzy_precision": 0.0, "fuzzy_recall": 0.0, "fuzzy_f1": 0.0}
    pairs = [(score, i, j) for i, p in enumerate(predicted) for j, r in enumerate(reference)
             if (score := line_overlap(p, r)) >= threshold]
    used_p, used_r, tp = set(), set(), 0
    for _, i, j in sorted(pairs, reverse=True):
        if i in used_p or j in used_r:
            continue
        used_p.add(i)
        used_r.add(j)
        tp += 1
    precision, recall = tp / len(predicted), tp / len(reference)
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return {"fuzzy_precision": precision, "fuzzy_recall": recall, "fuzzy_f1": f1}


def compression(original: str, kept: list[str]) -> float:
    return 1.0 - len("\n".join(kept).split("\n")) / len(original.split("\n"))


# --- rankers --------------------------------------------------------------------------------------------------

def keep_count(lines: list[str]) -> int:
    return max(1, int(len(lines) * RATIO))


def bm25_line_scores(task: str, lines: list[str]) -> list[float]:
    """scripts/evaluate_baselines.py baseline_bm25: lines are the documents, the query is the set of lowercased
    whitespace tokens of the task, idf = log((N - df + 0.5) / (df + 0.5) + 1), k1 1.5, b 0.75."""
    terms = set(task.lower().split())
    docs = [line.lower().split() for line in lines]
    count = len(docs)
    average = sum(len(doc) for doc in docs) / max(count, 1)
    frequency = {term: sum(1 for doc in docs if term in doc) for term in terms}
    scores = []
    for doc in docs:
        score = 0.0
        for term in terms:
            tf = doc.count(term)
            if not tf:
                continue
            idf = math.log((count - frequency[term] + 0.5) / (frequency[term] + 0.5) + 1)
            score += idf * tf * 2.5 / (tf + 1.5 * (1 - 0.75 + 0.75 * len(doc) / max(average, 1)))
        scores.append(score)
    return scores


def top_lines(lines: list[str], scores: list[float], k: int) -> list[str]:
    """The k best lines (ties: the later line, as the reference BM25's reverse sort), in their original order."""
    order = sorted(range(len(lines)), key=lambda i: (scores[i], i), reverse=True)[:k]
    return [lines[i] for i in sorted(order)]


def heuristic(arm: str, task: str, lines: list[str], k: int, rng: random.Random) -> list[str]:
    if len(lines) <= k:
        return list(lines)
    if arm == "random":
        return [lines[i] for i in sorted(rng.sample(range(len(lines)), k))]
    if arm == "first_n":
        return lines[:k]
    if arm == "last_n":
        return lines[-k:]
    return top_lines(lines, bm25_line_scores(task, lines), k)


def service_line_scores(url: str, task: str, lines: list[str], selection: dict) -> list[float]:
    """One entry per line, so every unit maps back to its line; a line with no unit (blank) never ranks."""
    entries = [{"role": "tool", "text": line} for line in lines]
    payload = {"entries": entries, "query": task, "selection": selection}
    request = urllib.request.Request(url.rstrip("/") + "/score", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as reply:
        result = json.loads(reply.read())
    if "error" in result:
        raise RuntimeError(result["error"])
    scores = [-math.inf] * len(lines)
    for unit in result["units"]:
        scores[unit["entry"]] = max(scores[unit["entry"]], unit["score"])
    return scores


# --- run ------------------------------------------------------------------------------------------------------

def clean(lines: list[str]) -> list[str]:
    return [line.strip() for line in lines if line.strip()]


def evaluate(kept: list[str], gold_raw: list[str], output: str) -> dict:
    predicted, gold = clean(kept), clean(gold_raw)
    return {**span_metrics(predicted, gold_raw), **fuzzy_metrics(predicted, gold),
            "recall_stripped": span_metrics(predicted, gold)["recall"], "compression": compression(output, kept)}


def load(split: str) -> list[dict]:
    from huggingface_hub import hf_hub_download

    path = hf_hub_download(DATASET, f"encoder_{split}.jsonl", repo_type="dataset")
    return [json.loads(line) for line in Path(path).open(encoding="utf-8")]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--split", default="test")
    parser.add_argument("--arms", default=",".join([*HEURISTIC_ARMS, *SERVICE_ARMS]))
    parser.add_argument("--limit", type=int, default=0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--out", default="logs_squeez")
    args = parser.parse_args()

    examples = load(args.split)
    if args.limit:
        examples = examples[:args.limit]
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    arms = args.arms.split(",")
    rng = random.Random(args.seed)
    rows, errors = [], 0
    started = time.time()
    with (out / f"rows_{args.split}.jsonl").open("w", encoding="utf-8") as sink:
        for index, example in enumerate(examples):
            task, output = example["task"], example["tool_output"]
            lines = output.split("\n")
            gold_raw = [line for line in example.get("relevant_lines") or [] if line.strip()]
            gold = clean(gold_raw)
            k = keep_count(lines)
            row = {"index": index, "tool_type": example.get("tool_type") or example.get("metadata", {}).get("tool_type"),
                   "source": example.get("source"), "lines": len(lines), "gold": len(gold), "k": k, "arms": {}}
            for arm in arms:
                try:
                    if arm in SERVICE_ARMS:
                        scores = service_line_scores(args.url, task, lines, SERVICE_ARMS[arm])
                        kept = list(lines) if len(lines) <= k else top_lines(lines, scores, k)
                        at_gold = top_lines(lines, scores, len(gold)) if gold else []
                    else:
                        kept = heuristic(arm, task, lines, k, rng)
                        at_gold = (top_lines(lines, bm25_line_scores(task, lines), len(gold))
                                   if arm == "bm25" and gold else None)
                    metrics = evaluate(kept, gold_raw, output)
                    if at_gold is not None and gold:
                        metrics["recall_at_gold_k"] = span_metrics(clean(at_gold), gold)["recall"]
                    row["arms"][arm] = metrics
                except Exception as caught:  # recorded; the example is left out of that arm's mean
                    errors += 1
                    row["arms"][arm] = {"error": f"{type(caught).__name__}: {caught}"[:300]}
            rows.append(row)
            sink.write(json.dumps(row) + "\n")
            if (index + 1) % 50 == 0:
                print(f"[{index + 1}/{len(examples)}] {time.time() - started:.0f}s errors {errors}", flush=True)

    keys = ["precision", "recall", "fuzzy_precision", "fuzzy_recall", "fuzzy_f1", "recall_stripped", "compression"]
    report = [f"Squeez {args.split}: {len(rows)} examples ({sum(1 for r in rows if not r['gold'])} with empty gold), "
              f"each ranker keeps max(1, int(lines * {RATIO})) lines; macro means; errors {errors}", ""]
    report.append(f"{'arm':14}" + "".join(f"{key[:12]:>13}" for key in keys) + f"{'R@gold-k':>10}{'R pos':>8}")
    for arm in arms:
        done = [r["arms"][arm] for r in rows if "error" not in r["arms"][arm]]
        positives = [r["arms"][arm] for r in rows if r["gold"] and "error" not in r["arms"][arm]]
        at_k = [m["recall_at_gold_k"] for m in positives if "recall_at_gold_k" in m]
        line = f"{arm:14}" + "".join(f"{statistics.mean(m[key] for m in done):13.3f}" for key in keys)
        line += f"{statistics.mean(at_k):10.3f}" if at_k else f"{'-':>10}"
        line += f"{statistics.mean(m['recall'] for m in positives):8.3f}"
        report.append(line)
    report += ["", "R@gold-k: recall when the ranker keeps exactly as many lines as the gold set (positives only);",
               "R pos: recall on examples with a non-empty gold set.",
               "Paper (Table 4, same test set): Squeez-2B P .80 R .86 F1 .80 (fuzzy) compression .92; Qwen 3.5 35B A3B "
               "zero-shot R .75; BM25 10% P .13 R .22; Random 10% R .10; First-N R .14; Last-N R .05."]
    by_type: dict = {}
    for row in rows:
        by_type.setdefault(row["tool_type"] or "?", []).append(row)
    report += ["", "recall by tool type (n): " + "  ".join(arms)]
    for tool, group in sorted(by_type.items(), key=lambda item: -len(item[1])):
        cells = []
        for arm in arms:
            values = [r["arms"][arm]["recall"] for r in group if "error" not in r["arms"][arm]]
            cells.append(f"{statistics.mean(values):.2f}" if values else "-")
        report.append(f"  {tool} ({len(group)}): " + "  ".join(cells))
    text = "\n".join(report)
    (out / f"score_{args.split}.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
