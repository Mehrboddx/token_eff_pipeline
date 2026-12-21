"""LongMemEval-V2 data, the text view of a trajectory, and the official prompts and scoring.

Text view. A trajectory is its goal, then for each state the agent's thought, its action, and the lines of the
state's accessibility tree that have not appeared earlier in the same trajectory (an element id like "[46]" is
ignored when comparing lines, so a page that is re-rendered with new ids adds nothing). Page layouts repeat from
state to state, so this keeps every distinct line once, at the state where it first appears: one 101-state
trajectory goes from 297k tokens of trees to about 60k. Each goal, thought, action and new tree line is one unit;
every ranker chooses among the same units. Screenshots are not used (text-only reader).

Official pieces, from a pinned clone of github.com/xiaowu0162/LongMemEval-V2 (--repo): the domain system prompts
(read from evaluation/harness.py without importing it, since it needs the openai package), the message layout
("### Memory context:" ... "### Question to answer:"), and the scoring functions of evaluation/qa_eval_metrics.py.

Medium gives each question its own haystack (387-500 trajectories). Units are built once per domain for every
trajectory in any of its Medium haystacks (the pool, sorted by id), and <domain>_medium.haystacks.json maps each
question to its haystack as pool positions, in the haystack's order.

    python -m integrations.lmev2.data --data third_party/lmev2-data --tier small --out logs_lmev2/units
    python -m integrations.lmev2.data --data third_party/lmev2-data --tier medium --out logs_lmev2/units
"""

import argparse
import ast
import gzip
import json
import re
import sys
import time
from pathlib import Path

from integrations.amabench.data import count_tokens

LLM_JUDGED = {"llm_abstention_checker", "llm_gotchas_checker"}
_ELEMENT_ID = re.compile(r"^\[\d+\]\s*")


def read_jsonl(path: Path) -> list[dict]:
    with path.open(encoding="utf-8") as source:
        return [json.loads(line) for line in source if line.strip()]


def load_questions(data: Path) -> dict[str, dict]:
    return {q["id"]: q for q in read_jsonl(data / "questions.jsonl")}


def load_haystack(data: Path, tier: str) -> dict[str, list[str]]:
    return json.loads((data / "haystacks" / f"lme_v2_{tier}.json").read_text(encoding="utf-8"))


def stream_trajectories(data: Path, wanted: set[str]):
    """The wanted trajectories, read line by line (the file is 1.2 GB)."""
    with (data / "trajectories.jsonl").open(encoding="utf-8") as source:
        for line in source:
            head = line[:80]
            match = re.search(r'"id":\s*"([^"]+)"', head)
            if match and match.group(1) not in wanted:
                continue
            trajectory = json.loads(line)
            if trajectory["id"] in wanted:
                yield trajectory


def trajectory_units(trajectory: dict, index: int) -> tuple[list[dict], dict]:
    """Units of one trajectory (index = its position in the haystack), and its rendering header."""
    units, seen = [], set()

    def add(state: int, kind: str, text: str):
        text = text.rstrip()
        if text.strip():
            units.append({"t": index, "s": state, "kind": kind, "text": text, "tokens": count_tokens(text)})

    add(-1, "goal", "Goal: " + " ".join((trajectory.get("goal") or "").split()))
    for state in trajectory["states"]:
        number = state["state_index"]
        add(number, "thought", "Thought: " + " ".join((state.get("thought") or "").split()))
        if state.get("action"):
            add(number, "action", f"Action: {state['action']}")
        for line in (state.get("accessibility_tree") or "").splitlines():
            key = _ELEMENT_ID.sub("", line.strip())
            if key and key not in seen:
                seen.add(key)
                add(number, "tree", line)
    states = {s["state_index"]: s.get("url") or "" for s in trajectory["states"]}
    meta = {"id": trajectory["id"], "outcome": trajectory.get("outcome") or "unknown", "states": states,
            "raw_tokens": sum(count_tokens(s.get("accessibility_tree") or "") for s in trajectory["states"])}
    return units, meta


def trajectory_header(meta: dict) -> str:
    return f"=== Trajectory {meta['id']} (outcome: {meta['outcome']}) ==="


def state_header(meta: dict, state: int) -> str:
    url = meta["states"].get(state, "")
    return "" if state < 0 else f"[state {state}] {url[:120] + ('…' if len(url) > 120 else '')}"


def render(units: list[dict], metas: list[dict], kept: list[int]) -> str:
    """Kept units in haystack order: each trajectory under its header, each state under its header (URL), the
    goal first; "…" where units of a state are left out between kept ones."""
    blocks, current_t, current_s, previous = [], None, None, None
    lines: list[str] = []
    for index in sorted(kept):
        unit = units[index]
        if unit["t"] != current_t:
            if lines:
                blocks.append("\n".join(lines))
            lines = [trajectory_header(metas[unit["t"]])]
            current_t, current_s, previous = unit["t"], None, None
        if unit["s"] != current_s:
            header = state_header(metas[unit["t"]], unit["s"])
            if header:
                lines.append(header)
            current_s, previous = unit["s"], None
        if previous is not None and index != previous + 1:
            lines.append("…")
        lines.append(unit["text"])
        previous = index
    if lines:
        blocks.append("\n".join(lines))
    return "\n\n".join(blocks)


def system_prompts(repo: Path) -> dict[str, str]:
    """DOMAIN_SYSTEM_PROMPTS of the official harness, read from its source."""
    tree = ast.parse((repo / "evaluation" / "harness.py").read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(getattr(t, "id", "") == "DOMAIN_SYSTEM_PROMPTS" for t in node.targets):
            return ast.literal_eval(node.value)
    raise RuntimeError("DOMAIN_SYSTEM_PROMPTS not found in the harness")


def user_message(memory: str, question: str) -> str:
    """The official message layout, text only (build_messages in evaluation/harness.py)."""
    return f"### Memory context:\n{memory if memory else '(empty)'}\n\n### Question to answer:\n{question}"


def metrics(repo: Path):
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    from evaluation import qa_eval_metrics  # the official scoring functions

    return qa_eval_metrics


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--tier", default="small", choices=["small", "medium"])
    parser.add_argument("--out", default="logs_lmev2/units")
    args = parser.parse_args()

    data, out = Path(args.data), Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    questions, haystack = load_questions(data), load_haystack(data, args.tier)
    for domain in ("web", "enterprise"):
        ids = {tuple(haystack[q]) for q, item in questions.items() if item["domain"] == domain}
        if args.tier == "small":
            if len(ids) != 1:
                raise RuntimeError(f"small {domain}: expected one shared haystack, found {len(ids)}")
            order = list(next(iter(ids)))
        else:
            order = sorted(set().union(*ids))
        position = {tid: i for i, tid in enumerate(order)}
        if args.tier != "small":
            stacks = {q: [position[t] for t in haystack[q]] for q, item in questions.items() if item["domain"] == domain}
            (out / f"{domain}_{args.tier}.haystacks.json").write_text(json.dumps(stacks), encoding="utf-8")
        t0 = time.time()
        found: dict[int, tuple[list[dict], dict]] = {}
        for trajectory in stream_trajectories(data, set(order)):
            i = position[trajectory["id"]]
            found[i] = trajectory_units(trajectory, i)
        if len(found) != len(order):
            raise RuntimeError(f"{domain}: {len(order) - len(found)} haystack trajectories missing")
        units = [u for i in range(len(order)) for u in found[i][0]]
        metas = [found[i][1] for i in range(len(order))]
        with gzip.open(out / f"{domain}_{args.tier}.units.jsonl.gz", "wt", encoding="utf-8") as sink:
            for unit in units:
                sink.write(json.dumps(unit, ensure_ascii=False) + "\n")
        (out / f"{domain}_{args.tier}.meta.json").write_text(json.dumps(metas), encoding="utf-8")
        raw = sum(m["raw_tokens"] for m in metas)
        print(f"{domain}: {len(order)} trajectories, {len(units)} units, {sum(u['tokens'] for u in units)} unit tokens "
              f"(trees {raw} tokens raw), {time.time() - t0:.0f}s", flush=True)


def load_haystacks(out: Path, domain: str, tier: str) -> dict[str, list[int]] | None:
    """Medium: each question's haystack as pool positions (None for Small, whose haystack is every unit)."""
    path = out / f"{domain}_{tier}.haystacks.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else None


def load_units(out: Path, domain: str, tier: str) -> tuple[list[dict], list[dict]]:
    with gzip.open(out / f"{domain}_{tier}.units.jsonl.gz", "rt", encoding="utf-8") as source:
        units = [json.loads(line) for line in source]
    metas = json.loads((out / f"{domain}_{tier}.meta.json").read_text(encoding="utf-8"))
    for meta in metas:
        meta["states"] = {int(k): v for k, v in meta["states"].items()}
    return units, metas


if __name__ == "__main__":
    main()
