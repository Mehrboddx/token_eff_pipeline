"""Senders for the Xie et al. communication setup (step 2): rebuild the sender's full context C for RepoBench and
write one coordination message per receiver step, under their budget (B = 128 tokens, which their enforcer counts as
3.5 characters per token, so at most 448 characters).

The released MA records hold the receiver's input but not C. RepoBench's 24 instances are rows 0-23 of
tianyang/repobench_python_v1.1 (cross_file_first): the repository, the target file and the gold snippet path match on
all 24. Their 80B sender's messages quote the next line and the snippets' code, so C here is the RepoBench row: the
import statements, every cross-file snippet with its path, the current file's code and the next line to write.

Arms (every message is at most 448 characters, and the receiver, its prompt and its conversation are unchanged):

  llm             Their sender: their system prompt, canonical_json encoding, B = 128, a per-instance sender
                  conversation (sender_context[:2000] plus the message, every step), truncated to 448 characters.
                  Gemini here, not their Qwen3-Next-80B.
  cpc_plain       Our system as it is (CPC-Mem): CPC + Provence fusion (W 0.25) ranks the lines of C against the
                  receiver's local view, and the top lines go out in their original order, as plain text.
  cpc_handoff     Our version for an agent pipeline, following the paper's points:
                  - the query is the receiver's pending decision (its local view) and the sender's most recent
                    state (the last entry of C), so the compression is about the step being handed over;
                  - every kept line carries the artifact it came from, because the receiver acts on artifacts, and
                    evidence it cannot map to a candidate is not receiver-usable (externalization);
                  - the message opens with the candidate artifacts ranked by their best line's score (decision
                    first, like their decision-header encoding, which helps the receiver absorb and close).
                  No model call, no question-type rules: the same units, queries and rendering for every input.
  bm25_handoff    The same as cpc_handoff, with BM25 ranking the lines.
  random_handoff  The same as cpc_handoff, with a random ranking (the floor: format without selection).

    python -m integrations.commbench.senders rows --out logs/commbench/repobench_rows.json
    python -m integrations.commbench.senders extractive --rows ... --arms cpc_handoff,cpc_plain,... --out-dir ...
    python -m integrations.commbench.senders llm --rows ... --model gemini-2.5-flash --out ...
"""

from __future__ import annotations

import argparse
import json
import random
import time
import urllib.request
from collections import defaultdict
from pathlib import Path

from integrations.commbench.scoring import candidate_lists

MA_FILE = Path("data/commbench/repobench/qwen-ma-9B-from-80B.jsonl")
CHAR_BUDGET = 448  # their BudgetEnforcer: 3.5 characters per token, B = 128
MESSAGE_HEADER = "[Coordination message from sender]\n"
CONSTRAINT_HEADER = "\n\n[CRITICAL CONSTRAINT:"
ROWS_URL = ("https://datasets-server.huggingface.co/rows?dataset=tianyang/repobench_python_v1.1"
            "&config=default&split=cross_file_first&offset=0&length=24")

# Their sender (selector/agents/ma_sequential.py, MIT), unchanged.
SENDER_SYSTEM_PROMPT = """You are the SENDER agent in a multi-agent coordination system.
You have access to the full task context (repository state, failing tests, plans).
Your job: encode the most important coordination information into a concise message
for the RECEIVER agent, who will execute the next action.

The receiver has LIMITED context — they can only see their local observation
plus YOUR message. You must convey:
1. What action to take (action_type)
2. Which artifact to target (file, test, config)
3. Key context the receiver needs to act correctly
4. Any critical constraints or dependencies

Respond with your coordination message. Be precise and information-dense.
Format your message as specified by the encoding format instruction."""
CANONICAL_JSON = ('Write your coordination message as a JSON object with keys: "action_type", "target_artifact", '
                  '"rationale", "context", "constraints".')


def split_receiver_input(receiver_input: str) -> tuple[str, str]:
    """A stored MA receiver input -> (local observation block, candidate constraint block)."""
    head, _, rest = receiver_input.partition(MESSAGE_HEADER)
    cut = rest.find(CONSTRAINT_HEADER)
    return head.rstrip("\n"), rest[cut:]


def build_receiver_input(observation: str, message: str, constraint: str) -> str:
    return f"{observation}\n\n{MESSAGE_HEADER}{message}{constraint}"


def first_steps(path: Path = MA_FILE) -> dict[str, dict]:
    out: dict[str, dict] = {}
    for line in path.open(encoding="utf-8"):
        row = json.loads(line)
        if row["instance_id"] not in out or row["step_t"] < out[row["instance_id"]]["step_t"]:
            out[row["instance_id"]] = row
    return out


def fetch_rows(out: Path) -> None:
    data = json.load(urllib.request.urlopen(ROWS_URL, timeout=60))
    rows = [item["row"] for item in data["rows"]]
    records = first_steps()
    for index, row in enumerate(rows):  # the instance ids follow the split's order
        record = records[f"repobench_{index:05d}"]
        assert row["repo_name"] in record["receiver_input"] and row["file_path"] in record["receiver_input"]
        assert row["context"][row["gold_snippet_index"]]["path"] == record["artifact_gold"]
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(rows), encoding="utf-8")
    print(f"{len(rows)} rows match the 24 instances -> {out}")


def context_entries(row: dict) -> list[dict]:
    """C as a list of entries (role = where the text comes from), oldest first: the task and imports, the
    cross-file snippets, the current file's code, and the most recent state (the line being written)."""
    entries = [{"role": "task", "text": f"Repository: {row['repo_name']}\nWrite the next line of {row['file_path']}.\n"
                                        f"{row['import_statement']}"}]
    entries += [{"role": item["path"], "text": item["snippet"]} for item in row["context"]]
    entries.append({"role": row["file_path"], "text": row["cropped_code"][-12000:]})
    entries.append({"role": "next line", "text": row["next_line"]})
    return entries


def context_text(row: dict, observation: str) -> str:
    """C as one prompt for the LLM sender: the receiver's local view (the task and its action schema, which their
    sender evidently saw: its messages are all `read` + a snippet path), then the full content of context_entries."""
    parts = [observation, "[Full context, visible only to you]",
             f"## Import Statements\n```python\n{row['import_statement']}\n```", "## Cross-File Snippets"]
    parts += [f"### [{k}] {item['path']}\n```python\n{item['snippet']}\n```" for k, item in enumerate(row["context"])]
    parts.append(f"## Current File Code (up to the cursor)\n```python\n{row['cropped_code'][-12000:]}\n```")
    parts.append(f"## Next line to be written\n```python\n{row['next_line']}\n```")
    return "\n\n".join(parts)


# ---------------------------------------------------------------- extractive senders

def make_units(entries: list[dict]):
    from integrations.cooperbench.compress_server import entries_to_units

    # Scorers see neutral roles: provenance is only put back when the message is rendered.
    neutral = [{"role": "context", "text": entry["text"]} for entry in entries]
    return entries_to_units(neutral, count_tokens=len)


def render_plain(units, chosen: set[int]) -> str:
    return "\n".join(unit.text for unit in units if unit.id in chosen)


def render_handoff(units, chosen: set[int], entries: list[dict], ranking: list[str]) -> str:
    lines = [f"EVIDENCE RANK (artifacts): {' > '.join(ranking)}"] if ranking else []
    previous = None
    for unit in units:
        if unit.id not in chosen:
            continue
        if unit.entry_index != previous:
            lines.append(f"[{entries[unit.entry_index]['role']}]")
            previous = unit.entry_index
        lines.append(unit.text)
    return "\n".join(lines)


def artifact_ranking(units, scores, entries, candidates: list[str], top: int = 3) -> list[str]:
    """Candidate artifacts ordered by the best score among the lines that came from them."""
    best: dict[str, float] = {}
    for unit, score in zip(units, scores):
        role = entries[unit.entry_index]["role"]
        if role in candidates:
            best[role] = max(best.get(role, float("-inf")), score)
    return sorted(best, key=lambda name: -best[name])[:top]


def pack(units, scores, render) -> tuple[str, set[int]]:
    """Greedy by score: add a line if the rendered message still fits in CHAR_BUDGET characters."""
    chosen: set[int] = set()
    text = render(chosen)
    for index in sorted(range(len(units)), key=lambda i: -scores[i]):
        trial = render(chosen | {units[index].id})
        if len(trial) <= CHAR_BUDGET:
            chosen.add(units[index].id)
            text = trial
    return text, chosen


class Scorers:
    def __init__(self, need_cpc: bool):
        from core.scorers import BM25Scorer
        from core.selection import SelectionConfig

        self.bm25 = BM25Scorer()
        self.selection = SelectionConfig(provence_weight=0.25)
        self.tokenwise = None
        if need_cpc:
            from eval.longmemeval import build_tokenwise

            self.tokenwise = build_tokenwise(compressor="cpc", cpc_preset="mistral", cpc_max_seq_length=6144,
                                             selection=self.selection)

    def scores(self, kind: str, units, queries: list[str], seed: int = 0) -> list[float]:
        from core.selection import SelectionConfig, fuse_scores

        if kind == "random":
            rng = random.Random(seed)
            return [rng.random() for _ in units]
        if kind == "bm25":
            return fuse_scores(self.bm25.score_units(units, queries), SelectionConfig())
        primary = self.tokenwise.model.score_units(units, queries)
        secondary = self.tokenwise.secondary.score_units(units, queries)
        if kind == "cpc_bm25":  # hybrid: BM25 at weight 0.5 (fixed before its result was seen), then Provence
            hybrid = SelectionConfig(provence_weight=0.25, lexical_weight=0.5)
            return fuse_scores(primary, hybrid, self.bm25.score_units(units, queries), secondary)
        return fuse_scores(primary, self.selection, None, secondary)


ARMS = {  # arm -> (scorer, queries include the sender's latest state, render)
    "cpc_plain": ("cpc", False, "plain"),
    "cpc_handoff": ("cpc", True, "handoff"),
    "bm25_handoff": ("bm25", True, "handoff"),
    "random_handoff": ("random", True, "handoff"),
    # Added after bm25_handoff beat cpc_handoff on this code benchmark: CPC + Provence + BM25 fused.
    "hybrid_handoff": ("cpc_bm25", True, "handoff"),
}


def extractive(rows_path: Path, arms: list[str], out_dir: Path) -> None:
    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    records = first_steps()
    scorers = Scorers(need_cpc=any(ARMS[arm][0].startswith("cpc") for arm in arms))
    out_dir.mkdir(parents=True, exist_ok=True)
    handles = {arm: (out_dir / f"{arm}.jsonl").open("w", encoding="utf-8") for arm in arms}
    for index, row in enumerate(rows):
        instance = f"repobench_{index:05d}"
        observation, constraint = split_receiver_input(records[instance]["receiver_input"])
        candidates, _ = candidate_lists(records[instance]["receiver_input"])
        entries = context_entries(row)
        units = make_units(entries)
        cache: dict[tuple, list[float]] = {}
        for arm in arms:
            kind, with_state, style = ARMS[arm]
            queries = [observation] + ([entries[-1]["text"]] if with_state else [])
            key = (kind, with_state)
            if key not in cache:
                t0 = time.time()
                cache[key] = scorers.scores(kind, units, queries, seed=index)
                print(f"{instance} {kind} state={with_state}: {len(units)} units, {time.time() - t0:.1f}s", flush=True)
            scores = cache[key]
            if style == "plain":
                message, chosen = pack(units, scores, lambda chosen: render_plain(units, chosen))
                ranking = []
            else:
                ranking = artifact_ranking(units, scores, entries, candidates)
                message, chosen = pack(units, scores, lambda chosen: render_handoff(units, chosen, entries, ranking))
            handles[arm].write(json.dumps({"instance_id": instance, "message": message, "ranking": ranking,
                                           "units_in": len(units), "units_kept": len(chosen),
                                           "chars": len(message)}, ensure_ascii=False) + "\n")
    for handle in handles.values():
        handle.close()
    print(f"wrote {', '.join(str(out_dir / f'{arm}.jsonl') for arm in arms)}")


# ---------------------------------------------------------------- LLM sender (their prompt)

def gemini_call(client, model: str, messages: list[dict], max_tokens: int) -> dict:
    from google.genai import types

    system = "\n".join(m["content"] for m in messages if m["role"] == "system")
    contents = [types.Content(role="user" if m["role"] == "user" else "model", parts=[types.Part(text=m["content"])])
                for m in messages if m["role"] != "system"]
    config = types.GenerateContentConfig(system_instruction=system, temperature=0.0, max_output_tokens=max_tokens,
                                         thinking_config=types.ThinkingConfig(thinking_budget=0))
    for attempt in range(5):
        try:
            response = client.models.generate_content(model=model, contents=contents, config=config)
            usage = response.usage_metadata
            return {"text": response.text or "", "in": usage.prompt_token_count or 0,
                    "out": usage.candidates_token_count or 0}
        except Exception as caught:  # rate limits and transient errors
            error = f"{type(caught).__name__}: {caught}"[:300]
            time.sleep(min(60, 5 * 2 ** attempt))
    return {"text": "", "in": 0, "out": 0, "error": error}


def llm(rows_path: Path, model: str, out: Path, price_in: float, price_out: float, cap: float,
        stateless: bool = False) -> None:
    """Their sender loop: each step's context is the receiver's view at that step (its step number) plus the full
    context, and the sender keeps one conversation per instance (sender_context[:2000] plus its message).
    `stateless`: one call per instance at step 0, no history, and that message is sent at every step (like the
    extractive senders)."""
    from google import genai

    rows = json.loads(rows_path.read_text(encoding="utf-8"))
    client = genai.Client(vertexai=True, location="global")
    steps: dict[str, list[dict]] = defaultdict(list)
    for line in MA_FILE.open(encoding="utf-8"):
        record = json.loads(line)
        steps[record["instance_id"]].append(record)
    done: dict[tuple, str] = {}  # resume: messages already written
    if out.exists():
        done = {(r["instance_id"], r["step_t"]): r["raw"] for r in map(json.loads, out.open(encoding="utf-8"))}
    spent = 0.0
    with out.open("a", encoding="utf-8") as handle:
        for index, row in enumerate(rows):
            instance = f"repobench_{index:05d}"
            history: list[dict] = []
            records = sorted(steps[instance], key=lambda r: r["step_t"])
            for record in records[:1] if stateless else records:
                step = None if stateless else record["step_t"]
                observation, constraint = split_receiver_input(record["receiver_input"])
                observation = observation.replace("[Your local observation]\n", "[The receiver's local observation]\n", 1)
                # ma_sequential.py: the candidate block is appended to the sender context too.
                step_context = context_text(row, observation) + constraint
                user = (f"{step_context}\n\n[Encoding instruction: {CANONICAL_JSON}]\n\n"
                        f"[Budget: Your message must fit in 128 tokens. Be maximally information-dense.]")
                if (instance, step) in done:
                    message = done[(instance, step)]
                else:
                    if spent >= cap:
                        raise SystemExit(f"cost cap ${cap} reached (${spent:.2f})")
                    reply = gemini_call(client, model, [{"role": "system", "content": SENDER_SYSTEM_PROMPT},
                                                        *history, {"role": "user", "content": user}], 128)
                    spent += reply["in"] / 1e6 * price_in + reply["out"] / 1e6 * price_out
                    message = reply["text"]
                    handle.write(json.dumps({"instance_id": instance, "step_t": step,
                                             "message": message[:CHAR_BUDGET], "raw": message,
                                             "truncated": len(message) > CHAR_BUDGET, "in": reply["in"],
                                             "out": reply["out"], "error": reply.get("error", ""),
                                             "model": model}, ensure_ascii=False) + "\n")
                    handle.flush()
                history += [{"role": "user", "content": step_context[:2000]}, {"role": "assistant", "content": message}]
            print(f"{instance} done, ${spent:.3f} so far", flush=True)
    print(f"spent ${spent:.3f} this run")


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("rows")
    p.add_argument("--out", type=Path, required=True)
    p = sub.add_parser("extractive")
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--arms", default=",".join(ARMS))
    p.add_argument("--out-dir", type=Path, required=True)
    p = sub.add_parser("llm")
    p.add_argument("--rows", type=Path, required=True)
    p.add_argument("--model", default="gemini-2.5-flash")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--price-in", type=float, default=0.30, help="$ per million input tokens")
    p.add_argument("--price-out", type=float, default=2.50, help="$ per million output tokens")
    p.add_argument("--cap", type=float, default=3.0, help="stop when this run's estimated cost reaches it ($)")
    p.add_argument("--stateless", action="store_true", help="one message per instance, no sender history")
    args = parser.parse_args()
    if args.cmd == "rows":
        fetch_rows(args.out)
    elif args.cmd == "extractive":
        extractive(args.rows, args.arms.split(","), args.out_dir)
    else:
        llm(args.rows, args.model, args.out, args.price_in, args.price_out, args.cap, args.stateless)


if __name__ == "__main__":
    main()
