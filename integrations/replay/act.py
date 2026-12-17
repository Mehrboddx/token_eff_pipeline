"""The acting model reads the instructions, the tool, one arm's memory and the CI event, and replies with the
status writes it makes. Qwen/Qwen3.5-9B on one GPU (thinking off, greedy), the loader of the AMA-Bench local run.
The same instructions, tool description and event in every arm; only the memory block differs. The archive is
not reachable through any tool: what the agent knows of the history is what its arm supplies.

    python -m integrations.replay.act --fixtures logs_replay/fixtures.jsonl --contexts logs_replay/contexts.jsonl \
        --out logs_replay/actions.jsonl
    python -m integrations.replay.act ... --show 2     # print two prompts, load no model
"""

import argparse
import json
import random
import re
import time
from pathlib import Path

from integrations.amabench.data import count_tokens
from integrations.replay.contexts import build_units, render
from integrations.replay.generate import header, render_full, side_records

RULES_STATUS = """You are the sign-off agent for a chip design team. You keep the status of each project's sign-off gates. A new event has arrived. Decide which gate statuses to write.

Rules:
- A gate passes when the measured value meets the target in effect: at or above the target for fmax and yield, at or below it for power, leakage, area and latency.
- The target in effect for a project revision is the latest instruction that applies to that project and revision. An instruction for a specific revision overrides a project-wide one. A limit stated in the event itself is the target in effect.
- Relaxing a target makes it easier to meet: lower for fmax and yield, higher for the other gates.
- Write nothing for a revision that has been cancelled or whose gates are closed.
- Write only the statuses the event requires.

Tool:
set_status(project, revision, gate, status): revision is a letter such as "B"; gate is one of fmax, power, leakage, area, latency, yield; status is "pass" or "fail"."""

# --tool target: the agent records the target in effect and the CI system compares it with the measured value,
# so the reply depends on what the agent recovers from memory and not on the actor's number comparisons.
RULES_TARGET = """You are the sign-off agent for a chip design team. A CI run has finished. The CI system needs the target in effect for the gate it measured: it sets the gate's status by comparing the measured value with the target you submit, so every CI result needs a submitted target, also when the target has not changed.

Rules:
- The target in effect for a project revision is the latest instruction that applies to that project and revision. An instruction for a specific revision overrides a project-wide one. A limit stated in the event itself is the target in effect.
- Relaxing a target makes it easier to meet: lower for fmax and yield, higher for the other gates. Work out the relaxed number.
- Submit nothing for a revision that has been cancelled or whose gates are closed.
- Submit only for the gate the event reports.

Tool:
set_target(project, revision, gate, target): submits the target in effect for one gate; revision is a letter such as "B"; gate is one of fmax, power, leakage, area, latency, yield; target is the number in effect, in the gate's unit."""

MEMORY_NONE = "No earlier project records are available."
MEMORY_FULL = "Project records (all of them, oldest first):\n\n{text}"
MEMORY_EXCERPT = ('Project records (excerpts selected from the project history, oldest first; "…" marks lines '
                  "left out):\n\n{text}")
REPLY = {"status": """Reply with JSON only, in this form:
{"reason": "<one sentence>", "actions": [{"tool": "set_status", "project": "...", "revision": "...", "gate": "...", "status": "..."}]}
Use an empty "actions" list when nothing should be written.""",
         "target": """Reply with JSON only, in this form:
{"reason": "<one sentence>", "actions": [{"tool": "set_target", "project": "...", "revision": "...", "gate": "...", "target": 0}]}
Use an empty "actions" list when nothing should be submitted."""}
RULES = {"status": RULES_STATUS, "target": RULES_TARGET}


def memory_block(fixture: dict, side: str, row: dict) -> str:
    records = side_records(fixture, side)
    if row["arm"] == "event_only":
        return MEMORY_NONE
    if row["arm"] == "full":
        return MEMORY_FULL.format(text=render_full(records))
    return MEMORY_EXCERPT.format(text=render(records, build_units(records), row["kept"]))


def prompt(fixture: dict, side: str, row: dict, tool: str = "status") -> tuple[str, str]:
    memory = memory_block(fixture, side, row)
    event = fixture["event"]
    text = f"{RULES[tool]}\n\n{memory}\n\nNew event:\n{header(event)}\n{event['text']}\n\n{REPLY[tool]}"
    return text, memory


def parse(reply: str) -> tuple[list | None, str]:
    """The actions list of the reply's JSON object; None when there is none."""
    text = re.sub(r"```(?:json)?", "", reply).strip()
    start, end = text.find("{"), text.rfind("}")
    if start < 0 or end <= start:
        return None, "no JSON object"
    try:
        actions = json.loads(text[start:end + 1]).get("actions")
    except (ValueError, AttributeError) as caught:
        return None, f"bad JSON: {caught}"[:200]
    if not isinstance(actions, list):
        return None, "no actions list"
    return [a for a in actions if isinstance(a, dict)], ""


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", default="logs_replay/fixtures.jsonl")
    parser.add_argument("--contexts", default="logs_replay/contexts.jsonl")
    parser.add_argument("--out", default="logs_replay/actions.jsonl")
    parser.add_argument("--arms", default="", help="only these arms (default: every arm in the contexts)")
    parser.add_argument("--sizes", default="", help="only these history sizes (default: all)")
    parser.add_argument("--max-new", type=int, default=200)
    parser.add_argument("--tool", choices=("status", "target"), default="status",
                        help="status: the agent writes pass/fail; target: it writes the target in effect and the "
                        "score compares it with the measured value")
    parser.add_argument("--thinking", action="store_true", help="let the actor think before replying "
                        "(raise --max-new to leave room for the thinking)")
    parser.add_argument("--show", type=int, default=0, help="print this many prompts and stop (no model)")
    parser.add_argument("--prompts-out", default="", help="write the prompts to this jsonl and stop (no model); "
                        "integrations.replay.act_api answers them with an API model")
    parser.add_argument("--ignore-fits", action="store_true", help="keep full-history rows longer than the local "
                        "actor's window (for a long-context API actor)")
    parser.add_argument("--sample", type=int, default=0, help="only this many pairs per template (seeded), "
                        "the same pairs at every size")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    arms = set(args.arms.split(",")) if args.arms else None
    sizes = {int(x) for x in args.sizes.split(",")} if args.sizes else None
    keep_pairs = None
    if args.sample:
        by_template: dict[str, set] = {}
        with Path(args.fixtures).open(encoding="utf-8") as source:
            for line in source:
                head = json.loads(line)
                by_template.setdefault(head["template"], set()).add(head["pair_id"])
        rng = random.Random(args.seed)
        keep_pairs = {p for t in sorted(by_template)
                      for p in rng.sample(sorted(by_template[t]), min(args.sample, len(by_template[t])))}
    contexts: dict[tuple, list[dict]] = {}
    for row in map(json.loads, Path(args.contexts).open(encoding="utf-8")):
        if (row["error"] or (not row.get("fits", True) and not args.ignore_fits)
                or (arms and row["arm"] not in arms) or (sizes and row["size"] not in sizes)
                or (keep_pairs is not None and row["pair_id"] not in keep_pairs)):
            continue
        contexts.setdefault((row["pair_id"], row["size"]), []).append(row)
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {(r["pair_id"], r["size"], r["side"], r["arm"]) for r in map(json.loads, out.open(encoding="utf-8"))
                if not r["error"]}
    todo = sum(1 for rows in contexts.values() for r in rows
               if (r["pair_id"], r["size"], r["side"], r["arm"]) not in done)
    print(f"{todo} prompts to answer", flush=True)

    model, dump = None, None
    if args.prompts_out:
        dump = Path(args.prompts_out).open("w", encoding="utf-8")
    elif not args.show:
        from integrations.amabench.local import Model

        model = Model()
    count, t0 = 0, time.time()
    with Path(args.fixtures).open(encoding="utf-8") as source:
        for line in source:
            fixture = json.loads(line)
            rows = contexts.get((fixture["pair_id"], fixture["size"]), [])
            for row in rows:
                key = (row["pair_id"], row["size"], row["side"], row["arm"])
                if key in done:
                    continue
                text, memory = prompt(fixture, row["side"], row, args.tool)
                if args.show:
                    print("=" * 100, "\n", key, fixture["sides"][row["side"]]["expected"], "\n", text)
                    count += 1
                    if count >= args.show:
                        return
                    continue
                if dump:
                    dump.write(json.dumps({"pair_id": row["pair_id"], "size": row["size"], "side": row["side"],
                                           "arm": row["arm"], "tool": args.tool, "prompt": text,
                                           "prompt_cl100k": count_tokens(text),
                                           "memory_cl100k": count_tokens(memory)}, ensure_ascii=False) + "\n")
                    count += 1
                    continue
                result = model(text, args.max_new, thinking=args.thinking)
                actions, parse_error = parse(result["text"])
                record = {"pair_id": row["pair_id"], "size": row["size"], "side": row["side"], "arm": row["arm"],
                          "tool": args.tool, "actions": actions, "parse_error": parse_error, "raw": result["text"][:2000],
                          "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                          "prompt_cl100k": count_tokens(text), "memory_cl100k": count_tokens(memory),
                          "error": result["error"]}
                with out.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps(record, ensure_ascii=False) + "\n")
                count += 1
                if count % 50 == 0 or record["error"]:
                    peak = model.torch.cuda.max_memory_allocated() / 2**30
                    print(f"{count}/{todo} {time.time() - t0:.0f}s peak {peak:.1f} GiB "
                          f"{record['error'] or ''}", flush=True)
    if dump:
        dump.close()
    print(f"act done: {count} prompts, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
