"""Accuracy per condition (the judge's yes rate), on the questions judged under
every condition. 95% intervals resample whole episodes (the 12 questions of
an episode share one trajectory). Breakdowns by question type (A recall,
B causal inference, C state updating, D state abstraction), domain, and
trajectory length.

    python -m integrations.amabench.score --episodes logs_ama/episodes.jsonl \
        --contexts logs_ama/contexts.jsonl --judged logs_ama/judged.jsonl
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

from integrations.hscbench.score import bootstrap

ORDER = ["trunc", "actions", "bm25", "random", "cpc", "act_random", "act_bm25", "act_cpc", "full",
         "ro", "h_actions", "h_act_random", "h_act_cpc", "h_full", "h_full_batch",  # ro, h_*: handoff.py
         "q_cpc", "ev_random", "ev_bm25", "ev_cpc"]  # evidence.py (receiver searches the trajectory)
PAIRS = [("act_cpc", "actions"), ("act_cpc", "act_random"), ("act_cpc", "act_bm25"), ("act_bm25", "actions"), ("act_bm25", "act_random"), ("act_cpc", "cpc"), ("act_cpc", "full"), ("act_random", "actions"), ("cpc", "bm25"), ("cpc", "random"), ("cpc", "trunc"), ("cpc", "actions"), ("cpc", "full"),
         ("bm25", "random"), ("bm25", "full"),
         ("h_act_cpc", "h_act_random"), ("h_act_cpc", "h_actions"), ("h_act_cpc", "h_full"), ("h_full", "full"),
         ("h_act_cpc", "act_cpc"), ("h_act_cpc", "ro"), ("h_act_cpc", "h_full_batch"), ("h_full_batch", "full"),
         ("h_act_random", "h_full_batch"),
         ("ev_cpc", "ev_random"), ("ev_cpc", "ev_bm25"), ("ev_cpc", "q_cpc"), ("ev_cpc", "act_cpc"), ("ev_cpc", "full"),
         ("ev_bm25", "bm25"), ("q_cpc", "act_cpc"),
         # budget sweep (contexts.py --suffix): the same layouts at 16k
         ("act_cpc_16k", "act_bm25_16k"), ("act_cpc_16k", "act_cpc"), ("act_bm25_16k", "act_bm25"),
         ("act_cpc_16k", "full"), ("act_bm25_16k", "full"),
         # local.py (Qwen3.5-9B in every role): l_r_* reads, l_s_* sends a message
         ("l_r_act_cpc", "l_r_full"), ("l_r_act_cpc", "l_r_bm25"), ("l_r_act_cpc", "l_r_trunc"),
         ("l_r_act_cpc", "l_r_act_random"), ("l_s_act_cpc", "l_s_full"), ("l_s_act_cpc", "l_s_full_batch"),
         ("l_s_act_cpc", "l_s_bm25"), ("l_s_act_cpc", "l_s_trunc"), ("l_s_act_cpc", "l_s_act_random"),
         ("l_s_act_cpc", "l_ro"), ("l_s_act_cpc", "l_r_act_cpc")]
LONG = 32_000


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", default="logs_ama/episodes.jsonl")
    parser.add_argument("--contexts", default="logs_ama/contexts.jsonl", help="one or more files, comma-separated")
    parser.add_argument("--judged", default="logs_ama/judged.jsonl", help="one or more files, comma-separated")
    parser.add_argument("--resamples", type=int, default=20000)
    parser.add_argument("--conditions", help="only these (comma-separated); questions must be judged under each")
    parser.add_argument("--exclude-episodes", help="a jsonl of episodes to leave out (e.g. the pilot, for a held-out score)")
    args = parser.parse_args()

    episodes = {e["episode_id"]: e for e in map(json.loads, Path(args.episodes).open(encoding="utf-8"))}
    if args.exclude_episodes:
        dropped = {json.loads(line)["episode_id"] for line in Path(args.exclude_episodes).open(encoding="utf-8")}
        episodes = {k: e for k, e in episodes.items() if k not in dropped}
        print(f"left out {len(dropped)} episodes listed in {args.exclude_episodes}")
    wanted = set(args.conditions.split(",")) if args.conditions else None
    meta = {qa["question_uuid"]: {"episode": e["episode_id"], "type": qa["type"], "domain": e["domain"],
                                   "length": "long (>=32k)" if e["full_tokens"] >= LONG else "short (<32k)",
                                   "full_tokens": e["full_tokens"]}
            for e in episodes.values() for qa in e["qa_pairs"]}
    tokens = {}  # (question, condition) -> context tokens
    for path in filter(Path.exists, map(Path, args.contexts.split(","))):
        for row in map(json.loads, path.open(encoding="utf-8")):
            if not row["error"]:
                tokens[(row["question_uuid"], row["condition"])] = row["tokens"]
    scores = defaultdict(dict)  # (reader, condition) -> question -> score
    unparsed = defaultdict(int)
    rows = [json.loads(line) for path in args.judged.split(",") for line in Path(path).open(encoding="utf-8")]
    for row in rows:
        if not row["error"] and row["question_uuid"] in meta and (wanted is None or row["condition"] in wanted):
            scores[(row["reader"], row["condition"])][row["question_uuid"]] = row["score"]
            unparsed[(row["reader"], row["condition"])] += not row["parsed"]

    for reader in sorted({key[0] for key in scores}):
        conditions = [c for c in ORDER if (reader, c) in scores] + sorted(c for r, c in scores if r == reader and c not in ORDER)
        common = sorted(set.intersection(*(set(scores[(reader, c)]) for c in conditions)))
        episodes_in = {meta[q]["episode"] for q in common}
        print(f"\n== reader {reader}: {len(common)} questions in {len(episodes_in)} episodes judged under every condition")
        print(f"   {'condition':9s} {'accuracy [95% CI]':26s} {'context tokens (median)':>24s}  unparsed")
        for condition in conditions:
            by_episode = defaultdict(list)
            for q in common:
                by_episode[meta[q]["episode"]].append(scores[(reader, condition)][q])
            mean, low, high = bootstrap(by_episode, args.resamples)
            kept = sorted(tokens[(q, condition)] for q in common if (q, condition) in tokens) \
                or (sorted(meta[q]["full_tokens"] for q in common) if condition == "full" else [-1])
            print(f"   {condition:12s} {mean:.3f} [{low:.3f}, {high:.3f}]  {kept[len(kept) // 2]:>18d}  "
                  f"{unparsed[(reader, condition)]}")
        for a, b in PAIRS:
            if a in conditions and b in conditions:
                by_episode = defaultdict(list)
                for q in common:
                    by_episode[meta[q]["episode"]].append(scores[(reader, a)][q] - scores[(reader, b)][q])
                mean, low, high = bootstrap(by_episode, args.resamples)
                print(f"   {a} - {b}: {mean:+.3f} [{low:+.3f}, {high:+.3f}]")
        for field in ("type", "domain", "length"):
            groups = defaultdict(list)
            for q in common:
                groups[meta[q][field]].append(q)
            print(f"   by {field}:")
            for group, ids in sorted(groups.items()):
                cells = "  ".join(f"{c} {sum(scores[(reader, c)][q] for q in ids) / len(ids):.3f}" for c in conditions)
                print(f"     {str(group):14s} n={len(ids):4d}  {cells}")


if __name__ == "__main__":
    main()
