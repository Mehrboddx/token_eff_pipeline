"""Deterministic check of every reply, and the paired analysis.

Outcome of one reply (one side of a pair):
    correct        exactly the expected write (or no write when none is expected)
    missed         no write when one was expected
    false_action   a write when the revision's gates are closed
    wrong_target   writes, none to the expected project, revision and gate (e.g. the sibling project)
    trap           the expected gate written with the status the misleading record gives
                   (a superseded target, the sibling project's target, rev. Q's target unrelaxed)
    wrong_status   the expected gate written with the other status, for another reason
    extra_writes   the expected write plus writes to other gates
    unparsable     no JSON actions list

With --tool target replies (set_target), a write's status is what the CI system would set: the event's measured
value against the target the agent wrote; a write to another gate than the event's has no measurement.

A pair counts as correct when both sides are (the draft's metric: both actions right). Pairs are independent
(each has its own world), so intervals are a bootstrap over pairs; p is the exact McNemar test on pairs.
Evidence: the context holds every sentence the expected action depends on (one of the alternatives in each
group). Grounding splits the wrong replies by whether that evidence was in the context.

    python -m integrations.replay.score --fixtures logs_replay/fixtures.jsonl --contexts logs_replay/contexts.jsonl \
        --actions logs_replay/actions.jsonl --baseline bm25
"""

import argparse
import json
import math
import random
from collections import Counter, defaultdict
from pathlib import Path

from integrations.replay.generate import passes

OUTCOMES = ("correct", "missed", "false_action", "wrong_target", "trap", "wrong_status", "extra_writes", "unparsable")
ORDER = ("event_only", "recent", "random", "bm25", "dense", "cpc", "cpc_fusion", "provence", "full")


def norm_revision(value) -> str:
    text = str(value or "").strip().lower()
    for prefix in ("revision", "rev.", "rev"):
        if text.startswith(prefix):
            text = text[len(prefix):]
    return text.strip().upper()


def key(action: dict) -> tuple:
    return (str(action.get("project") or "").strip().lower(), norm_revision(action.get("revision")),
            str(action.get("gate") or "").strip().lower())


def check(actions: list | None, expected: dict, trap_status: str | None) -> str:
    if actions is None:
        return "unparsable"
    writes = [a for a in actions if str(a.get("tool") or "set_status").strip().lower() == "set_status"]
    if expected["tool"] == "no_action":
        return "correct" if not writes else "false_action"
    if not writes:
        return "missed"
    hits = [a for a in writes if key(a) == key(expected)]
    if not hits:
        return "wrong_target"
    statuses = {str(a.get("status") or "").strip().lower() for a in hits}
    if statuses != {expected["status"]}:
        return "trap" if trap_status and statuses == {trap_status} else "wrong_status"
    return "extra_writes" if len(writes) > len(hits) else "correct"


def to_status(actions: list | None, event: dict) -> list | None:
    """set_target writes as the status the CI system sets: the event's measurement against the written target."""
    if actions is None:
        return None
    measured = {key({"project": f["project"], "revision": f["revision"], "gate": f["gate"]}): f["measured"]
                for f in event["facts"] if f.get("kind") == "event"}
    out = []
    for a in actions:
        if str(a.get("tool") or "set_target").strip().lower() != "set_target":
            continue
        gate = str(a.get("gate") or "").strip().lower()
        status = "unknown"
        try:
            target = float(a.get("target"))
            if key(a) in measured:
                status = "pass" if passes(gate, measured[key(a)], target) else "fail"
        except (TypeError, ValueError):
            pass
        out.append({**a, "tool": "set_status", "status": status})
    return out


def mcnemar(b: int, c: int) -> float:
    """Exact two-sided McNemar p from the discordant counts."""
    n = b + c
    if n == 0:
        return 1.0
    tail = sum(math.comb(n, k) for k in range(min(b, c) + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def bootstrap(diffs: list[int], resamples: int, seed: int = 0) -> tuple[float, float]:
    rng = random.Random(seed)
    n = len(diffs)
    means = sorted(sum(diffs[rng.randrange(n)] for _ in range(n)) / n for _ in range(resamples))
    return means[int(0.025 * resamples)], means[int(0.975 * resamples) - 1]


def load_meta(path: Path) -> dict:
    """(pair, size) -> template, distance, and each side's expected action and trap (records left out)."""
    meta = {}
    with path.open(encoding="utf-8") as source:
        for line in source:
            f = json.loads(line)
            meta[(f["pair_id"], f["size"])] = {"template": f["template"], "distance": f["distance"],
                                              "sides": f["sides"], "split": f["split"],
                                              "event": f["event"]}
    return meta


def pct(x: float) -> str:
    return f"{100 * x:5.1f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", default="logs_replay/fixtures.jsonl")
    parser.add_argument("--contexts", default="logs_replay/contexts.jsonl")
    parser.add_argument("--actions", default="logs_replay/actions.jsonl")
    parser.add_argument("--baseline", default="bm25")
    parser.add_argument("--resamples", type=int, default=10000)
    parser.add_argument("--out", default="", help="also write per-reply outcomes here (jsonl)")
    args = parser.parse_args()

    meta = load_meta(Path(args.fixtures))
    contexts = {(r["pair_id"], r["size"], r["side"], r["arm"]): r
                for r in map(json.loads, Path(args.contexts).open(encoding="utf-8")) if not r["error"]}
    outcome, rows = {}, []
    for r in map(json.loads, Path(args.actions).open(encoding="utf-8")):
        if r["error"]:
            continue
        m = meta[(r["pair_id"], r["size"])]
        side = m["sides"][r["side"]]
        actions = to_status(r["actions"], m["event"]) if r.get("tool") == "target" else r["actions"]
        result = check(actions, side["expected"], side["trap_status"])
        k = (r["pair_id"], r["size"], r["side"], r["arm"])
        outcome[k] = result
        context = contexts.get(k, {})
        rows.append({**{f: r[f] for f in ("pair_id", "size", "side", "arm")}, "outcome": result,
                     "template": m["template"], "distance": m["distance"], "evidence": context.get("evidence"),
                     "memory_cl100k": r["memory_cl100k"], "prompt_tokens": r["prompt_tokens"]})
    if args.out:
        with Path(args.out).open("w", encoding="utf-8") as sink:
            for row in rows:
                sink.write(json.dumps(row) + "\n")

    # pair-level correctness: both sides answered and both correct
    pairs: dict[tuple, dict] = defaultdict(dict)  # (size, arm) -> pair_id -> bool
    for (pair, size, side, arm), result in outcome.items():
        other = outcome.get((pair, size, "B" if side == "A" else "A", arm))
        if other is not None and side == "A":
            pairs[(size, arm)][pair] = result == "correct" and other == "correct"
    by_cell = defaultdict(list)
    for row in rows:
        by_cell[(row["size"], row["arm"])].append(row)

    arms = [a for a in ORDER if any(arm == a for _, arm in by_cell)] + sorted(
        {arm for _, arm in by_cell} - set(ORDER))
    for size in sorted({s for s, _ in by_cell}):
        print(f"\n=== history size {size} cl100k tokens; memory budget {next(iter(contexts.values()))['budget']} ===")
        print(f"{'arm':<11} {'pairs':>5} {'pair ok':>7} {'reply ok':>8} {'evidence':>8} {'mem tok':>7} {'prompt':>7}  "
              + " ".join(f"{o[:7]:>7}" for o in OUTCOMES[1:]))
        for arm in arms:
            cell = by_cell.get((size, arm))
            if not cell:
                continue
            p = pairs[(size, arm)]
            counts = Counter(r["outcome"] for r in cell)
            ev = [r["evidence"] for r in cell if r["evidence"] is not None]
            print(f"{arm:<11} {len(p):>5} {pct(sum(p.values()) / max(1, len(p))):>7} "
                  f"{pct(counts['correct'] / len(cell)):>8} {pct(sum(ev) / len(ev)) if ev else '    -':>8} "
                  f"{sum(r['memory_cl100k'] for r in cell) / len(cell):>7.0f} "
                  f"{sum(r['prompt_tokens'] for r in cell) / len(cell):>7.0f}  "
                  + " ".join(f"{counts[o]:>7}" for o in OUTCOMES[1:]))
        base = pairs.get((size, args.baseline))
        if base:
            print(f"\npaired against {args.baseline} (pair ok; difference in points, 95% bootstrap CI, exact McNemar p):")
            for arm in arms:
                if arm == args.baseline or (size, arm) not in pairs:
                    continue
                common = sorted(set(pairs[(size, arm)]) & set(base))
                if not common:
                    continue
                diffs = [int(pairs[(size, arm)][q]) - int(base[q]) for q in common]
                lo, hi = bootstrap(diffs, args.resamples)
                b, c = sum(d == 1 for d in diffs), sum(d == -1 for d in diffs)
                print(f"  {arm:<11} n {len(common):>4}  {100 * sum(diffs) / len(common):+6.1f}  "
                      f"[{100 * lo:+6.1f}, {100 * hi:+6.1f}]  wins {b:>3} losses {c:>3}  p {mcnemar(b, c):.3f}")
        print("\npair ok by template and distance:")
        templates = sorted({meta[(q, size)]["template"] for (s, _), p in pairs.items() if s == size for q in p})
        print(f"  {'arm':<11} " + " ".join(f"{t[:12]:>12}" for t in templates) + f" {'far':>6} {'near':>6}")
        for arm in arms:
            p = pairs.get((size, arm))
            if not p:
                continue
            cells = []
            for t in templates:
                hits = [ok for q, ok in p.items() if meta[(q, size)]["template"] == t]
                cells.append(f"{pct(sum(hits) / len(hits)) if hits else '-':>12}")
            for d in ("far", "near"):
                hits = [ok for q, ok in p.items() if meta[(q, size)]["distance"] == d]
                cells.append(f"{pct(sum(hits) / len(hits)) if hits else '-':>6}")
            print(f"  {arm:<11} " + " ".join(cells))
        print("\ngrounding (wrong replies with evidence-bearing templates): evidence in context / not in context")
        for arm in arms:
            wrong = [r for r in by_cell.get((size, arm), []) if r["outcome"] != "correct" and r["evidence"] is not None]
            if wrong:
                present = sum(bool(r["evidence"]) for r in wrong)
                print(f"  {arm:<11} {present:>4} / {len(wrong) - present:>4}")


if __name__ == "__main__":
    main()
