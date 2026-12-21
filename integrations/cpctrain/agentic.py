"""Next-decision training examples for CPC's recipe, from coding-agent trajectories.

CQR (the recipe's data) asks: which sentence of a Wikipedia context answers this question? An agent's memory has a
different job: which earlier lines of its history does the agent need for its next decision? These examples are
labelled by what the agent actually did next, with no model and no hand-written rules about kinds of steps:

  history  = the lines of the earlier tool outputs and commands (the task text included), deduplicated, inside a
             character window that ends just before the latest tool output; lines found in more than 5% of runs
             (the harness's own instructions and tool docs) are left out;
  question = the agent's present situation: the task's title and the latest tool output; NOT its next command;
  positive = the one tool-output or task line holding the most of the next command's arguments' specific strings
             (paths, names, numbers: strings found in at most --max-df lines of the window and not in the question);
             a step is skipped when no such line holds one or two tie (earlier commands stay in the history as
             context and negatives: as positives they are mostly the agent reopening a file it opened before);
  negatives = history lines holding none of them: half the most word-overlapping with the question, half random.

The rows have CQR's fields (segments, question, pos_sent_idx, neg_samples), so integrations.cpctrain.train reads them
with --extra. Source: nebius/SWE-agent-trajectories (80k SWE-agent runs on SWE-bench-extra / SWE-bench dev
repositories, cc-by-4.0); at most 2 runs per issue, runs whose patch passed first (--passed-only: only those;
a failed run's steps still show which earlier lines its commands used). None of our test sets
(LongMemEval-V2: WebArena/WorkArena histories; the project replay; AMA-Bench) comes from these repositories.
A run's instance id decides its split (1 in 20 to val), so no repository issue sits in both.

    python -m integrations.cpctrain.agentic --cache /hf2 --shards 0,1,2,3 --out logs_cpctrain/agentic.jsonl
"""

import argparse
import hashlib
import json
import random
import re
from collections import Counter
from pathlib import Path

REPO = "nebius/SWE-agent-trajectories"
BOILERPLATE = re.compile(r"^\((Open file|Current directory):.*\)$|^bash-\$$")
TOKEN = re.compile(r"[A-Za-z0-9_][A-Za-z0-9_./:-]*[A-Za-z0-9_]")
WORD = re.compile(r"[a-z0-9_]{3,}")
COMMAND = re.compile(r"```[a-z]*\n(.*?)```", re.S)


def lines_of(text: str, max_chars: int, template: frozenset = frozenset()) -> list[str]:
    out = []
    for raw in (text or "").splitlines():
        line = raw.strip()
        if len(line) < 8 or BOILERPLATE.match(line) or line in template:
            continue
        out.append(line[:max_chars])
    return out


def command_of(text: str) -> str:
    """The agent's command: the last fenced block of its turn (SWE-agent's format), else the whole turn."""
    blocks = COMMAND.findall(text or "")
    return blocks[-1] if blocks else (text or "")


def specific(token: str) -> bool:
    """A path, a name or a number rather than a word: holds a digit, '.', '/', '_' or ':', an inner capital, or is
    at least 6 characters long."""
    return (len(token) >= 6 or (len(token) >= 2 and any(c.isdigit() or c in "._/:" for c in token))
            or (len(token) >= 4 and any(c.isupper() for c in token[1:])))


def title_of(task: str) -> str:
    after = task.split("ISSUE:", 1)[-1]
    for line in after.splitlines():
        if line.strip():
            return line.strip()[:200]
    return ""


def template_lines(trajectories, share: float) -> frozenset:
    """Lines found in more than `share` of the runs: the agent harness's own text (instructions, tool docs)."""
    count = Counter()
    for trajectory in trajectories:
        count.update({line.strip() for t in trajectory if t.get("text") for line in t["text"].splitlines()})
    return frozenset(line for line, n in count.items() if n > share * len(trajectories))


def examples(trajectory: list[dict], rng: random.Random, args, template: frozenset) -> list[dict]:
    turns = [t for t in trajectory if t.get("role") in ("user", "ai") and t.get("text")]
    if len(turns) < 6 or turns[0]["role"] != "user":
        return []
    title = title_of(turns[0]["text"])
    found = []
    for t in range(4, len(turns)):
        if turns[t]["role"] != "ai" or turns[t - 1]["role"] != "user":
            continue
        latest = turns[t - 1]["text"]
        history = []  # (line) in order, earlier tool outputs, the task, and earlier commands as "$ <line>"
        for turn in turns[:t - 1]:
            if turn["role"] == "user":
                history += lines_of(turn["text"], args.max_line, template)
            else:
                history += ["$ " + x for x in lines_of(command_of(turn["text"]), args.max_line, template)]
        seen, window, size = set(), [], 0
        for line in reversed(history):  # latest occurrence of each line, inside the character window
            if line in seen:
                continue
            if size + len(line) + 1 > args.window_chars:
                break
            seen.add(line)
            window.append(line)
            size += len(line) + 1
        window.reverse()
        if len(window) < 2 * args.negatives + 4:
            continue
        question = (f"Task: {title}\nLatest output:\n"
                    + "\n".join(lines_of(latest, args.max_line, template))[:args.query_chars])
        tokens_of = [set(TOKEN.findall(line)) for line in window]
        df = Counter(tok for toks in tokens_of for tok in toks)
        excluded = set(TOKEN.findall(question))
        command = command_of(turns[t]["text"]).strip()
        tool = command.split(maxsplit=1)[0] if command else ""
        wanted = {tok for tok in TOKEN.findall(command)  # the command's arguments; its first word names the tool
                  if tok != tool and specific(tok) and tok not in excluded and 0 < df[tok] <= args.max_df}
        if not wanted:
            continue
        hits = [len(toks & wanted) for toks in tokens_of]
        observed = [h if args.command_positives or not window[i].startswith("$ ") else 0 for i, h in enumerate(hits)]
        best = max(observed)
        if best == 0 or observed.count(best) > 1:
            continue
        pos = observed.index(best)
        free = [i for i, h in enumerate(hits) if h == 0]
        if len(free) < args.negatives:
            continue
        q_words = set(WORD.findall(question.lower()))
        overlap = sorted(free, key=lambda i: -len(q_words & set(WORD.findall(window[i].lower()))))
        hard = overlap[:args.pool // 2]
        rest = [i for i in free if i not in set(hard)]
        negs = hard + rng.sample(rest, min(len(rest), args.pool - len(hard)))
        found.append({"segments": window, "question": question, "pos_sent_idx": pos, "neg_samples": negs,
                      "step": t, "wanted": sorted(wanted & tokens_of[pos])})
    return rng.sample(found, min(args.per_run, len(found)))


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--cache", default=None)
    parser.add_argument("--shards", default="0,1,2,3", help="which of the 12 parquet shards to read")
    parser.add_argument("--files", default="", help="local parquet files instead of the Hub shards (comma-separated)")
    parser.add_argument("--out", required=True)
    parser.add_argument("--passed-only", action="store_true", help="only runs whose patch passed")
    parser.add_argument("--per-run", type=int, default=2, help="examples kept per run (steps sampled at random)")
    parser.add_argument("--per-issue", type=int, default=2, help="runs kept per issue (several models solved each)")
    parser.add_argument("--max-examples", type=int, default=0, help="cap on train examples (0: no cap)")
    parser.add_argument("--window-chars", type=int, default=12000)
    parser.add_argument("--query-chars", type=int, default=1200)
    parser.add_argument("--max-line", type=int, default=300)
    parser.add_argument("--max-df", type=int, default=2)
    parser.add_argument("--negatives", type=int, default=2)
    parser.add_argument("--pool", type=int, default=20)
    parser.add_argument("--command-positives", action="store_true",
                        help="let an earlier command be the positive too (default: only tool-output and task lines)")
    parser.add_argument("--template-runs", type=int, default=1000)
    parser.add_argument("--template-share", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    import pyarrow.parquet as pq

    rng = random.Random(args.seed)
    if args.files:
        files = args.files.split(",")
    else:
        from huggingface_hub import hf_hub_download

        files = [hf_hub_download(REPO, f"data/train-{int(s):05d}-of-00012.parquet", repo_type="dataset",
                                 cache_dir=args.cache) for s in args.shards.split(",")]
    rows, runs, used, template, per_issue = [], 0, 0, None, Counter()
    for f in files:
        runs_of = pq.read_table(f, columns=["instance_id", "model_name", "target", "trajectory"]).to_pylist()
        runs_of.sort(key=lambda r: (r["instance_id"], not r["target"]))  # passing runs first
        if template is None:
            template = template_lines([r["trajectory"] for r in runs_of[:args.template_runs]], args.template_share)
            print(f"{len(template)} harness lines (in more than {args.template_share:.0%} of "
                  f"{min(len(runs_of), args.template_runs)} runs) left out", flush=True)
        for r in runs_of:
            iid = r["instance_id"]
            if (args.passed_only and not r["target"]) or per_issue[iid] >= args.per_issue:
                continue
            per_issue[iid] += 1
            runs += 1
            made = examples(r["trajectory"], rng, args, template)
            used += bool(made)
            split = "val" if int(hashlib.md5(iid.encode()).hexdigest(), 16) % 20 == 0 else "train"
            rows += [{**e, "instance_id": iid, "model": r["model_name"], "passed": bool(r["target"]),
                      "split": split} for e in made]
        del runs_of
        print(f"{Path(f).name}: {runs} runs read, {used} gave examples, {len(rows)} examples", flush=True)
    rng.shuffle(rows)
    if args.max_examples:
        train = [r for r in rows if r["split"] == "train"][:args.max_examples]
        rows = train + [r for r in rows if r["split"] == "val"]
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    with out.open("w", encoding="utf-8") as fh:
        for r in rows:
            fh.write(json.dumps(r) + "\n")
    n = Counter(r["split"] for r in rows)
    print(f"wrote {len(rows)} examples (train {n['train']}, val {n['val']}; from passing runs "
          f"{sum(r['passed'] for r in rows)}, issues {len({r['instance_id'] for r in rows})}) "
          f"from {used} of {runs} runs -> {out}")


if __name__ == "__main__":
    main()
