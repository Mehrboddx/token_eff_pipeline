"""What the reader sees for each question, at one token budget (cl100k).

    trunc    the reference long-context truncation (first 70% + last 30% of the
             trajectory's tokens), cut to the budget; the same for every question
    bm25     the reference BM25 (one document per step, whitespace tokens), steps
             taken by score while they fit, shown in step order
    actions  the agent's actions alone, latest first while they fit, in step order
    random   the compressor service with a random ranking (same units and layout as cpc)
    cpc      the compressor service: CPC + Provence fusion, query = the question
    act_cpc  the action log (at most half the budget) + CPC-selected observation
             lines in the rest, each under its step
    act_random  the same layout, observation lines ranked at random
    act_bm25    the same layout, observation lines ranked by BM25 against the question (the service's units,
                packing and rendering, computed here on the CPU: no service needed)

Excerpts from the service keep each step's own number ([step N, ...]); exact
repeats are kept, since the same line at two steps can answer different questions.
The full trajectory (condition `full`) is assembled by the reader step.

    python -m integrations.amabench.contexts --episodes logs_ama/episodes.jsonl \
        --out logs_ama/contexts.jsonl --budget 4000 --url http://127.0.0.1:8765
"""

import argparse
import json
import re
import threading
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from integrations.amabench.data import _encoding, count_tokens, step_text
from integrations.hscbench.trajectories import cap_observation

CONDITIONS = ("trunc", "bm25", "actions", "random", "cpc", "act_random", "act_cpc", "act_bm25")
CUT_MARK = "\n[... middle of the trajectory cut ...]\n"


def step_block(step: dict) -> str:
    return f"Step {step.get('turn_idx', 0)}:\n{step_text(step)}\n"


def truncate(text: str, budget: int) -> str:
    """First 70% and last 30% of the budget, as the reference LongContextMethod does."""
    ids = _encoding().encode(text, disallowed_special=())
    if len(ids) <= budget:
        return text
    room = budget - count_tokens(CUT_MARK)
    head = int(room * 0.7)
    return _encoding().decode(ids[:head]) + CUT_MARK + _encoding().decode(ids[len(ids) - (room - head):])


def fit(blocks: list[str], order: list[int], budget: int) -> list[int]:
    """Indices of the blocks taken in `order` while they fit, in their original order."""
    kept, used = [], 0
    for index in order:
        cost = count_tokens(blocks[index]) + 1
        if used + cost <= budget:
            kept.append(index)
            used += cost
    return sorted(kept)


def pack(blocks: list[str], order: list[int], budget: int) -> str:
    return "\n".join(blocks[index] for index in fit(blocks, order, budget))


def bm25_context(trajectory: list[dict], question: str, budget: int) -> str:
    from rank_bm25 import BM25Okapi

    blocks = [step_block(step) for step in trajectory]
    scores = BM25Okapi([block.lower().split() for block in blocks]).get_scores(question.lower().split())
    return pack(blocks, sorted(range(len(blocks)), key=lambda i: -scores[i]), budget)


def action_blocks(trajectory: list[dict]) -> list[str]:
    return [f"Step {step.get('turn_idx', 0)}: Action: {step.get('action') or ''}" for step in trajectory]


def actions_context(trajectory: list[dict], budget: int) -> str:
    blocks = action_blocks(trajectory)
    return pack(blocks, list(range(len(blocks) - 1, -1, -1)), budget)


def okapi_scores(docs: list[list[str]], query: list[str], k1: float = 1.5, b: float = 0.75,
                 epsilon: float = 0.25) -> list[float]:
    """BM25Okapi exactly as rank_bm25 (the reference baseline's library) scores, without the dependency."""
    import math
    from collections import Counter

    count = len(docs)
    average = sum(map(len, docs)) / max(1, count)
    frequency = Counter(word for doc in docs for word in set(doc))
    idf = {word: math.log(count - n + 0.5) - math.log(n + 0.5) for word, n in frequency.items()}
    floor = epsilon * sum(idf.values()) / max(1, len(idf))
    idf = {word: value if value >= 0 else floor for word, value in idf.items()}
    query = [word for word in query if word in idf]
    scores = []
    for doc in docs:
        terms = Counter(doc)
        norm = k1 * (1 - b + b * len(doc) / average) if average else k1
        scores.append(sum(idf[word] * terms[word] * (k1 + 1) / (terms[word] + norm) for word in query if terms[word]))
    return scores


_UNIT_CACHE: dict = {}  # trajectory text hash -> (units, lowercased word lists); the 12 questions of an episode share it
_UNIT_LOCK = threading.Lock()


def local_compress(payload: dict) -> dict:
    """The compressor service's /compress for {"selector": "bm25"}: the same units (lines, sentences, short
    pieces joined), greedy packing and rendering, ranked by BM25 against the query over word tokens (so "m101,"
    matches "m101"; stronger than the reference baseline's whitespace split). CPU only."""
    from core.selection import SelectionConfig, select_units
    from integrations.cooperbench.compress_server import units_with_indents
    from integrations.cooperbench.render import render_excerpt

    entries, budget = payload["entries"], int(payload["budget"])
    key = (hash("\n".join(entry.get("text") or "" for entry in entries)), bool(payload.get("dedupe", True)))
    with _UNIT_LOCK:
        cached = _UNIT_CACHE.get(key)
    if cached is None:
        units = units_with_indents(entries, count_tokens, dedupe=bool(payload.get("dedupe", True)))[0]
        cached = (units, [re.findall(r"\w+", unit.text.lower()) for unit in units],
                  sum(count_tokens(entry.get("text") or "") for entry in entries))
        with _UNIT_LOCK:
            if len(_UNIT_CACHE) >= 4:
                _UNIT_CACHE.pop(next(iter(_UNIT_CACHE)))
            _UNIT_CACHE[key] = cached
    units, words, tokens_in = cached
    if tokens_in <= budget or not units:
        selected = units
    else:
        scores = okapi_scores(words, re.findall(r"\w+", (payload.get("query") or "").lower()))
        selected = [units[index] for index in select_units(units, scores, budget, count_tokens, SelectionConfig())]
    return {"text": render_excerpt(selected, entries), "units_in": len(units), "units_kept": len(selected), "ms": None}


def compress(url: str, payload: dict) -> dict:
    if payload.get("selector") == "bm25":
        return local_compress(payload)
    request = urllib.request.Request(url.rstrip("/") + "/compress", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as reply:
        return json.loads(reply.read())


def service_entries(trajectory: list[dict]) -> list[dict]:
    return [{"role": "tool", "label": "action and observation", "step": step.get("turn_idx", 0),
             "text": f"Action: {step.get('action') or ''}\nObservation: {cap_observation(step.get('observation') or '')}"}
            for step in trajectory]


def service_context(trajectory: list[dict], question: str, budget: int, url: str, extra: dict) -> dict:
    """One service call, refitted (at most 4 times) until the rendered excerpt, labels
    included, is within the budget."""
    entries = service_entries(trajectory)
    asked = budget
    for _ in range(4):
        payload = {"entries": entries, "query": question, "budget": asked, "dedupe": False, **extra}
        result = compress(url, payload)
        tokens = count_tokens(result["text"])
        if tokens <= budget:
            break
        asked -= tokens - budget
    return {"text": result["text"], "ms": result.get("ms"), "units_in": result.get("units_in"),
            "units_kept": result.get("units_kept")}


_OBSERVATION_BLOCK = re.compile(r"^\[step (\d+), observation\]$", re.MULTILINE)


def actions_with_excerpts(trajectory: list[dict], question: str, budget: int, url: str, extra: dict) -> dict:
    """The action log (latest first, at most half the budget) plus lines the
    service selects from the observations only, each under its step:

        Step 7: Action: go to safe 1
        --- observation (excerpt) ---
        The safe 1 is closed.

    `extra` sets the ranking (empty: CPC fusion; {"selector": "random", ...})."""
    blocks = action_blocks(trajectory)
    with_actions = {trajectory[index].get("turn_idx", 0)
                    for index in fit(blocks, list(range(len(blocks) - 1, -1, -1)), budget // 2)}
    entries = [{"role": "tool", "label": "observation", "step": step.get("turn_idx", 0),
                "text": cap_observation(step.get("observation") or "")} for step in trajectory]

    def assemble(excerpt: str) -> str:
        parts = _OBSERVATION_BLOCK.split(excerpt)  # [before, step, lines, step, lines, ...]
        kept = {int(parts[i]): parts[i + 1].strip() for i in range(1, len(parts) - 1, 2)}
        blocks = []
        for step in trajectory:
            number = step.get("turn_idx", 0)
            if number not in with_actions and not kept.get(number):
                continue
            block = f"Step {number}:" + (f" Action: {step.get('action') or ''}" if number in with_actions else "")
            if kept.get(number):
                block += f"\n--- observation (excerpt) ---\n{kept[number]}"
            blocks.append(block)
        return "\n\n".join(blocks)

    skeleton = count_tokens(assemble(""))
    room = asked = budget - skeleton
    result, text = {}, assemble("")
    for _ in range(4):
        if asked <= 0:
            text = assemble("")
            break
        payload = {"entries": entries, "query": question, "budget": asked, "dedupe": False, **extra}
        result = compress(url, payload)
        text = assemble(result["text"])
        size = count_tokens(text)
        if size <= budget:
            break
        asked = int(asked * room / max(1, size - skeleton)) - 5
    return {"text": text, "ms": result.get("ms"), "units_in": result.get("units_in"),
            "units_kept": result.get("units_kept"), "action_tokens": skeleton}


def build(episode: dict, qa: dict, condition: str, budget: int, url: str) -> dict:
    trajectory, question = episode["trajectory"], qa["question"]
    row = {"episode_id": episode["episode_id"], "question_uuid": qa["question_uuid"], "condition": condition,
           "budget": budget, "error": ""}
    try:
        if condition == "trunc":
            row["text"] = truncate("\n".join(step_block(step) for step in trajectory), budget)
        elif condition == "bm25":
            row["text"] = bm25_context(trajectory, question, budget)
        elif condition == "actions":
            row["text"] = actions_context(trajectory, budget)
        elif condition == "random":
            row.update(service_context(trajectory, question, budget, url, {"selector": "random", "seed": 0}))
        elif condition == "cpc":
            row.update(service_context(trajectory, question, budget, url, {}))
        elif condition == "act_cpc":
            row.update(actions_with_excerpts(trajectory, question, budget, url, {}))
        elif condition == "act_random":
            row.update(actions_with_excerpts(trajectory, question, budget, url, {"selector": "random", "seed": 0}))
        elif condition == "act_bm25":
            row.update(actions_with_excerpts(trajectory, question, budget, url, {"selector": "bm25"}))
        else:
            raise ValueError(f"unknown condition {condition}")
    except Exception as caught:  # recorded, and retried on the next run
        row.update(text="", error=f"{type(caught).__name__}: {caught}"[:500])
    row["tokens"] = count_tokens(row["text"])
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", default="logs_ama/episodes.jsonl")
    parser.add_argument("--out", default="logs_ama/contexts.jsonl")
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--workers", type=int, default=2, help="the service scores one request at a time")
    parser.add_argument("--exclude", default="", help="episodes file whose episodes are skipped (the pilot)")
    parser.add_argument("--per-domain", type=int, default=0, help="then sample this many episodes per domain")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--suffix", default="", help="appended to each row's condition, e.g. _8k for a budget sweep")
    args = parser.parse_args()

    out = Path(args.out)
    done = set()
    if out.exists():
        done = {(row["question_uuid"], row["condition"]) for row in map(json.loads, out.open(encoding="utf-8"))
                if not row["error"]}
    episodes = [json.loads(line) for line in Path(args.episodes).open(encoding="utf-8")]
    if args.exclude:
        skip = {json.loads(line)["episode_id"] for line in Path(args.exclude).open(encoding="utf-8")}
        episodes = [episode for episode in episodes if episode["episode_id"] not in skip]
    if args.per_domain:
        from integrations.amabench.data import sample

        episodes = sample(episodes, args.per_domain, args.seed)
    # longest trajectories last, so a slow one does not hold up the rest
    jobs = [(episode, qa, condition) for episode in sorted(episodes, key=lambda e: e["full_tokens"])
            for qa in episode["qa_pairs"] for condition in args.conditions.split(",")
            if (qa["question_uuid"], condition + args.suffix) not in done]
    lock = threading.Lock()

    def run(job):
        row = build(*job, args.budget, args.url)
        row["condition"] += args.suffix
        with lock, out.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        for count, row in enumerate(pool.map(run, jobs), 1):
            if count % 50 == 0 or row["error"]:
                print(f"[{count}/{len(jobs)}] {row['condition']} tokens {row['tokens']} ms {row.get('ms')} "
                      f"{'ERROR ' + row['error'] if row['error'] else 'ok'}", flush=True)


if __name__ == "__main__":
    main()
