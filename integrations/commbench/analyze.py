"""Step-2 results: hit_joint per sender arm on RepoBench, with paired comparisons over the 24 tasks.

For each arm: hit_joint over the 480 records, and against a reference arm: the mean per-task difference with a
95% bootstrap CI (10,000 resamples of the 24 tasks, seed 0), a sign test over tasks (better / worse), and an exact
McNemar test over records. Also a probe selector in the spirit of their gain - tax rule: one no-message receiver
probe (the receiver-only arm); when the probe's answer is the artifact the message ranks first, skip the message
(it would add tokens, not information), otherwise send it.

    python -m integrations.commbench.analyze --dir logs/commbench/step2 --ref rb_ro_online
"""

from __future__ import annotations

import argparse
import json
import random
import re
from collections import defaultdict
from math import comb
from pathlib import Path


def load(path: Path) -> dict[tuple[str, int], dict]:
    return {(r["instance_id"], r["step_t"]): r for r in map(json.loads, path.open(encoding="utf-8"))}


def binom_two_sided(k: int, n: int) -> float:
    if n == 0:
        return 1.0
    tail = sum(comb(n, i) for i in range(0, min(k, n - k) + 1)) / 2**n
    return min(1.0, 2 * tail)


def per_task(records: dict) -> dict[str, float]:
    sums: dict[str, list[int]] = defaultdict(list)
    for (instance, _), row in records.items():
        sums[instance].append(int(row["hit_joint"]))
    return {k: sum(v) / len(v) for k, v in sums.items()}


def compare(a: dict, b: dict, resamples: int = 10000) -> dict:
    keys = sorted(set(a) & set(b))
    ta, tb = per_task({k: a[k] for k in keys}), per_task({k: b[k] for k in keys})
    tasks = sorted(ta)
    diffs = [ta[t] - tb[t] for t in tasks]
    rng = random.Random(0)
    boots = sorted(sum(diffs[rng.randrange(len(diffs))] for _ in diffs) / len(diffs) for _ in range(resamples))
    better, worse = sum(d > 0 for d in diffs), sum(d < 0 for d in diffs)
    only_a = sum(bool(a[k]["hit_joint"]) and not b[k]["hit_joint"] for k in keys)
    only_b = sum(bool(b[k]["hit_joint"]) and not a[k]["hit_joint"] for k in keys)
    return {"diff": 100 * sum(diffs) / len(diffs), "ci": (100 * boots[int(0.025 * resamples)], 100 * boots[int(0.975 * resamples)]),
            "tasks": (better, worse), "sign_p": binom_two_sided(min(better, worse), better + worse),
            "mcnemar": (only_a, only_b), "mcnemar_p": binom_two_sided(min(only_a, only_b), only_a + only_b)}


def message_pick(message: str, ranking: list | None) -> str | None:
    """The artifact a message points to: its top-ranked artifact, or the target_artifact of a JSON message."""
    if ranking:
        return ranking[0]
    match = re.search(r'"target_artifact"\s*:\s*"([^"]*)"', message or "")
    return match.group(1) if match else None


def loss_split(arms: dict, msgs_dir: Path) -> None:
    """Their loss terms, per step: does the message point to the gold artifact (else: externalization loss), and
    when it does, does the receiver act on it (else: absorption/closure loss)."""
    print("\nloss split (steps): message points to gold -> receiver right / wrong;  message does not -> right / wrong")
    for name, records in arms.items():
        arm = name.removeprefix("rb_")
        path = next((p for p in (msgs_dir / f"{arm}.jsonl", msgs_dir / f"repobench_{arm}.jsonl") if p.exists()), None)
        if path is None:
            continue
        table: dict = {}
        for m in map(json.loads, path.open(encoding="utf-8")):
            table[(m["instance_id"], m.get("step_t"))] = message_pick(m["message"], m.get("ranking"))
        counts = defaultdict(int)
        for key, row in records.items():
            pick = table.get(key, table.get((key[0], None)))
            gold = row["gold"][1]
            counts[(pick == gold, bool(row["hit_joint"]))] += 1
        print(f"  {name:22s} points to gold {counts[(True, True)]:3d} / {counts[(True, False)]:3d}   "
              f"does not {counts[(False, True)]:3d} / {counts[(False, False)]:3d}")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", type=Path, required=True)
    ap.add_argument("--ref", default="rb_ro_online")
    ap.add_argument("--msgs", type=Path, default=None, help="message files (for the probe selector's rankings)")
    args = ap.parse_args()
    arms = {p.stem: load(p) for p in sorted(args.dir.glob("rb_*.jsonl"))}
    ref = arms.get(args.ref)
    print(f"{'arm':22s} {'n':>4s} {'hit_joint':>9s}   vs {args.ref}: diff [95% CI], tasks +/-, sign p, McNemar")
    for name, records in arms.items():
        hj = sum(bool(r["hit_joint"]) for r in records.values()) / len(records)
        line = f"{name:22s} {len(records):4d} {hj:9.3f}"
        if ref is not None and name != args.ref:
            c = compare(records, ref)
            line += (f"   {c['diff']:+5.1f} [{c['ci'][0]:+5.1f}, {c['ci'][1]:+5.1f}]  {c['tasks'][0]}/{c['tasks'][1]}"
                     f"  p {c['sign_p']:.3f}  {c['mcnemar'][0]}/{c['mcnemar'][1]} p {c['mcnemar_p']:.3f}")
        print(line)
    if args.msgs is not None:
        loss_split(arms, args.msgs)
    if ref is None or args.msgs is None:
        return
    print("\nprobe selector (skip the message when the no-message answer is its top-ranked artifact):")
    for name, records in arms.items():
        arm = name.removeprefix("rb_")
        path = next((p for p in (args.msgs / f"{arm}.jsonl", args.msgs / f"repobench_{arm}.jsonl") if p.exists()), None)
        if path is None or name == args.ref:
            continue
        top = {(m["instance_id"], m.get("step_t")): message_pick(m["message"], m.get("ranking"))
               for m in map(json.loads, path.open(encoding="utf-8"))}
        chosen, sent = {}, 0
        for key, row in records.items():
            skip = ref[key]["artifact_pred"] == top.get(key, top.get((key[0], None)))
            chosen[key] = ref[key] if skip else row
            sent += not skip
        hj = sum(bool(r["hit_joint"]) for r in chosen.values()) / len(chosen)
        c = compare(chosen, ref)
        print(f"  {name:20s} hit_joint {hj:.3f}, message sent on {sent}/{len(chosen)} steps; vs ref {c['diff']:+.1f} "
              f"[{c['ci'][0]:+.1f}, {c['ci'][1]:+.1f}]")


if __name__ == "__main__":
    main()
