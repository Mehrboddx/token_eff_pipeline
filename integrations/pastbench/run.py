"""PAST-Bench task continuation with project memory (the paper's always_on_evaluation.tex, "Task continuation on
PAST-Bench"): a later fresh-session episode gets one arm's memory of the records saved before it, and the
benchmark's own task grader scores what the agent then does. Same acting model (Qwen3.5-9B, greedy), tools, prompt,
turn limit and wall limit in every arm; only the memory block before the task prompt differs.

The archive. Every non-control episode of every family is run once with no memory (stage base); its transcript
(task prompt, the agent's replies and tool calls, the tool results) is a session of original records. A family's
home fixture (update families: earlier sessions, the memory file and skill files the benchmark restores before the
first episode) is a session too. What an episode may see follows the family's history_plan: from_anchor episodes
see the family's non-control sessions up to the anchor's save_after (the checkpoint, restored for every arm);
continue episodes see the non-control sessions before them; fresh episodes see nothing. The home fixture comes with
any non-empty history. Control episodes are not part of anyone's history and are not scored here.

Conditions and arms (memory = cl100k tokens of the rendered block, budget 4,000 as in the paper):
    own:  none   no memory (current session only)
          full   every visible record, when it fits (the size is logged)
          bm25   records ranked by BM25 against the task prompt, packed to the budget, rendered oldest first
          cpcq   the same with the CPC-trained Qwen3-Embedding-4B scorer (cpcq@4b, the best scorer on LME-V2)
          llm    a structured memory the acting model rewrites after each visible session (it sees only the
                 records available at each update; its calls are counted)
    pool: the episode's visible records plus every other family's sessions as unrelated traffic (before them):
          bm25, cpcq (full does not fit)

Scores, both from the benchmark's grader with the LLM judge off: completion (the grader's task completion with its
mechanism caps off: those caps check the benchmark agent's own memory tools, which no arm here has) and native
(caps on). The primary set is the evaluation episodes with a non-empty history; SM02_constraint_retention and
EP03_recall_then_modify (the paper's pilot families) are reported apart from the 24 held-out families.

    python -m integrations.pastbench.run base     --out logs_pastbench           # 9B (starts serve.py)
    python -m integrations.pastbench.run contexts --out logs_pastbench --cpcq-adapter .../qwen3-emb-4b
    python -m integrations.pastbench.run write    --out logs_pastbench           # 9B: the llm arm's memory
    python -m integrations.pastbench.run arms     --out logs_pastbench           # 9B: every arm's episodes
    python -m integrations.pastbench.run summary  --out logs_pastbench

The native sequential condition (the tex: "the benchmark's native sequential condition also tests what happens when
each arm builds its own history"): bm25, cpcq and llm each run every family's non-control episodes in order, and an
episode's memory comes from that arm's own earlier runs (home fixture included); none is stage base. The 4B scorer
and the 9B agent do not fit on GPU 1 together, so it goes in rounds, each arm one episode further per round:
    native_contexts (4B: bm25 and cpcq memory for each arm's next episode), native_run (9B: those episodes, and the
    llm arm's notes), native_status (prints NATIVE_PENDING n), native_summary (native_summary.txt)
"""

import argparse
import gc
import glob
import hashlib
import json
import math
import os
import random
import re
import subprocess
import sys
import time
from pathlib import Path

PILOT = ("SM02_constraint_retention", "EP03_recall_then_modify")
BUDGET = 4000
FULL_MAX = 28000  # cl100k tokens of memory the full arm may use (the 9B endpoint takes 40k Qwen tokens of prompt)
MAX_LINE = 400
INTRO = ("Memory from earlier sessions with this user (original records, oldest first). Use it if it bears on the "
         "request; the request below is the task.\n\n{memory}\n\n=== Current request ===\n")
LLM_INTRO = ("Memory from earlier sessions with this user (notes kept by the assistant). Use it if it bears on the "
             "request; the request below is the task.\n\n{memory}\n\n=== Current request ===\n")
WRITER = """You maintain the long-term memory of a personal assistant agent. Each new session starts with only this \
memory, not the transcripts. Below are the current memory and the transcript of a session that just ended.

Rewrite the memory so later sessions can act correctly: keep durable instructions, preferences, rules, constraints, \
procedures, decisions and facts, with the exact names, IDs, values and scopes; when something was corrected or \
replaced, keep the current version and say what it replaced. Drop one-off details. Write structured notes of at most \
{budget} tokens. Reply with the memory only.

=== Current memory ===
{memory}

=== Session transcript ===
{session}"""


def jl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")


def tokens(text: str) -> int:
    from integrations.amabench.data import count_tokens

    return count_tokens(text)


# ---------------------------------------------------------------- the benchmark's families and histories

def families(tasks: Path, only: list[str] | None = None) -> list[dict]:
    import yaml

    out = []
    for path in sorted(glob.glob(str(tasks / "*" / "*" / "family.yaml"))):
        spec = yaml.safe_load(open(path, encoding="utf-8"))
        if only and spec["family_id"] not in only:
            continue
        folder = Path(path).parent
        roles = {e: json.load(open(folder / e / "expectations.json", encoding="utf-8")).get("bucket_role", "")
                 for e in spec["episode_order"]}
        home = ""
        for override in (spec.get("episode_overrides") or {}).values():
            if isinstance(override, dict) and override.get("initial_home_fixture_dir"):
                home = override["initial_home_fixture_dir"]
        out.append({"id": spec["family_id"], "dir": folder, "order": spec["episode_order"], "roles": roles,
                    "plan": spec.get("history_plan") or {}, "home": home})
    return out


def histories(family: dict) -> dict[str, list[str]]:
    """Episode -> the non-control episodes whose sessions it may see (see the module docstring)."""
    order, roles = family["order"], family["roles"]
    learnable = [e for e in order if roles[e] != "control"]
    anchors = {a["name"]: a["save_after"] for a in family["plan"].get("anchors", [])}
    seen = {}
    for branch in family["plan"].get("branches", []):
        for episode in branch["episodes"]:
            if branch["mode"] == "from_anchor":
                cut = order.index(anchors[branch["anchor"]])
                seen[episode] = [e for e in learnable if order.index(e) <= cut]
            elif branch["mode"] == "continue":
                seen[episode] = [e for e in learnable if order.index(e) < order.index(episode)]
            else:
                seen[episode] = []
    return seen


def chunks(text: str) -> list[str]:
    out = []
    for line in (text or "").splitlines():
        line = line.strip()
        while len(line) > MAX_LINE:
            cut = line.rfind(" ", 0, MAX_LINE)
            cut = cut if cut > MAX_LINE // 2 else MAX_LINE
            out.append(line[:cut])
            line = line[cut:].strip()
        if line:
            out.append(line)
    return out


def trace_lines(trace_path: Path) -> list[str]:
    """A no-memory run's transcript as record lines (the system prompt is the harness's, left out)."""
    from past_bench.trace.reader import load_trace

    _, messages, _, _, _, _ = load_trace(trace_path)
    names, lines = {}, []
    for event in messages:
        message = event.message
        for block in message.content:
            kind = getattr(block, "type", "")
            if message.role == "system":
                continue
            if kind == "text":
                speaker = "User" if message.role == "user" else "Assistant"
                lines += [f"{speaker}: {line}" for line in chunks(block.text)]
            elif kind == "tool_use":
                names[block.id] = block.name
                lines += chunks(f"Assistant called {block.name}({json.dumps(block.input, ensure_ascii=False)})")
            elif kind == "tool_result":
                body = "\n".join(part.text for part in block.content)
                try:  # one key per line, so a record is a unit of its own
                    body = json.dumps(json.loads(body), ensure_ascii=False, indent=1)
                except (json.JSONDecodeError, TypeError):
                    pass
                lines += [f"{names.get(block.tool_use_id, 'tool')} result: {line}" for line in chunks(body)]
    return lines


def home_sessions(pastbench: Path, home: str) -> list[dict]:
    if not home:
        return []
    root = pastbench / home
    out = []
    for path in sorted((root / "sessions").glob("*.json")):
        data = json.load(open(path, encoding="utf-8"))
        lines = []
        for message in data.get("messages", []):
            speaker = "User" if message.get("role") == "user" else "Assistant"
            lines += [f"{speaker}: {line}" for line in chunks(text_of(message.get("content")))]
        out.append({"source": "earlier chat session", "lines": lines})
    if (root / "memories" / "MEMORY.md").exists():
        out.append({"source": "the assistant's memory file",
                    "lines": chunks((root / "memories" / "MEMORY.md").read_text(encoding="utf-8"))})
    for path in sorted((root / "skills").glob("*/SKILL.md")):
        out.append({"source": f"the assistant's skill file {path.parent.name}",
                    "lines": chunks(path.read_text(encoding="utf-8"))})
    return out


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        return "\n".join(part.get("text", "") for part in content if isinstance(part, dict))
    return ""


# ---------------------------------------------------------------- running one episode

class Endpoint:
    """serve.py in a subprocess on the GPU, for the lifetime of a stage."""

    def __init__(self, port: int, module: str = "integrations.pastbench.serve"):
        import httpx

        self.url = f"http://127.0.0.1:{port}/v1"
        self.process = subprocess.Popen([sys.executable, "-m", module, "--port", str(port)],
                                        cwd=str(Path(__file__).resolve().parents[2]))
        for _ in range(600):
            try:
                if httpx.get(f"{self.url}/models", timeout=2).status_code == 200:
                    return
            except httpx.HTTPError:
                pass
            if self.process.poll() is not None:
                raise RuntimeError("serve.py exited")
            time.sleep(2)
        raise RuntimeError("serve.py did not come up")

    def close(self):
        self.process.terminate()
        self.process.wait(60)

    def context_full(self) -> int:
        """How many agent turns the endpoint has ended because the prompt no longer fit (serve.py's /v1/stats)."""
        import httpx

        return httpx.get(f"{self.url}/stats", timeout=10).json()["context_full"]

    def chat(self, prompt: str, max_tokens: int = 1536) -> dict:
        import httpx

        reply = httpx.post(f"{self.url}/chat/completions", timeout=900, json={
            "model": "local", "messages": [{"role": "user", "content": prompt}], "max_tokens": max_tokens}).json()
        if "choices" not in reply:
            return {"text": "", "error": json.dumps(reply)[:300], "prompt_tokens": 0, "completion_tokens": 0}
        return {"text": reply["choices"][0]["message"]["content"], "error": "",
                "prompt_tokens": reply["usage"]["prompt_tokens"],
                "completion_tokens": reply["usage"]["completion_tokens"]}


def run_episode(pastbench: Path, family: dict, episode: str, memory: str, intro: str, endpoint: Endpoint,
                trace_dir: Path, wall_scale: float) -> dict:
    from past_bench.cli import _grade_with_optional_params, _resolve_tasks_dir
    from past_bench.config import load_config
    from past_bench.graders.registry import get_grader
    from past_bench.models.scoring import compute_task_score
    from past_bench.models.task import TaskDefinition
    from past_bench.runner.loop import run_task
    from past_bench.runner.providers.openai_compat import OpenAICompatProvider
    from past_bench.runner.services import ServiceManager
    from past_bench.trace.reader import load_trace

    cfg = load_config(pastbench / "config.yaml")
    task_yaml = family["dir"] / episode / "task.yaml"
    task = TaskDefinition.from_yaml(task_yaml)
    if memory:
        task.prompt.text = intro.format(memory=memory) + task.prompt.text
    task.environment.timeout_seconds = int(task.environment.timeout_seconds * wall_scale)
    tasks_dir = _resolve_tasks_dir(task_yaml)
    provider = OpenAICompatProvider(model_id="qwen3.5-9b", api_key="unused", base_url=endpoint.url, temperature=0.0)
    trace_dir.mkdir(parents=True, exist_ok=True)
    full_before = endpoint.context_full()
    t0 = time.time()
    with ServiceManager(task.services, cwd=tasks_dir.parent):
        trace_path = run_task(task, provider, trace_dir=trace_dir, prompt_cfg=cfg.prompt, model_cfg=cfg.model,
                              media_cfg=cfg.media)
    wall = time.time() - t0
    _, messages, dispatches, media, end, audit = load_trace(trace_path)
    grader = get_grader(task.task_id, tasks_dir=tasks_dir, task_dir=task_yaml.parent)
    native = _grade_with_optional_params(grader, messages, dispatches, task, audit_data=audit, judge=None,
                                         media_events=media)
    if hasattr(grader, "_load_expectations"):
        load = grader._load_expectations
        grader._load_expectations = lambda t: {**load(t), "apply_mechanism_caps": False}
    uncapped = _grade_with_optional_params(grader, messages, dispatches, task, audit_data=audit, judge=None,
                                           media_events=media)
    usage = [m.usage for m in messages]
    return {"completion": uncapped.completion, "native": native.completion,
            "task_score_native": compute_task_score(native),
            "turns": len([m for m in messages if m.message.role == "assistant"]),
            "input_tokens": sum(u.input_tokens for u in usage), "output_tokens": sum(u.output_tokens for u in usage),
            "wall_s": round(wall, 1), "trace": str(trace_path),
            "context_full": int(endpoint.context_full() > full_before)}


# ---------------------------------------------------------------- memory per arm

def sessions_of(args, fams: list[dict]) -> tuple[list[dict], dict]:
    """Every session of the archive (home fixtures, then no-memory runs of non-control episodes) and, per family,
    which of them each episode may see."""
    base = {(r["family"], r["episode"]): r for r in jl(args.out / "base.jsonl") if not r.get("error")}
    sessions, visible = [], {}
    for family in fams:
        home_ids = []
        for item in home_sessions(args.pastbench, family["home"]):
            home_ids.append(len(sessions))
            sessions.append({**item, "family": family["id"], "episode": "home"})
        ids = {}
        for episode in family["order"]:
            if family["roles"][episode] == "control" or (family["id"], episode) not in base:
                continue
            ids[episode] = len(sessions)
            sessions.append({"family": family["id"], "episode": episode, "source": "earlier chat session",
                             "lines": trace_lines(Path(base[(family["id"], episode)]["trace"]))})
        for episode, seen in histories(family).items():
            if family["roles"].get(episode) != "evaluation":
                continue
            own = [ids[e] for e in seen if e in ids]
            visible[(family["id"], episode)] = (home_ids + own) if own else []
    return sessions, visible


def render(sessions: list[dict], kept: dict[int, list[int]]) -> str:
    """Kept lines under their session headers, sessions oldest first (archive order), lines in session order."""
    parts = []
    for number, sid in enumerate(sorted(kept), 1):
        parts.append(f"### Session {number} ({sessions[sid]['source']})\n"
                     + "\n".join(sessions[sid]["lines"][i] for i in sorted(kept[sid])))
    return "\n\n".join(parts)


def pack(sessions: list[dict], units: list[tuple[int, int]], scores, budget: int) -> str:
    import numpy as np

    order = np.argsort(-np.asarray(scores, dtype=np.float64), kind="stable")
    kept, used = {}, 0
    for index in order.tolist():
        sid, line = units[index]
        cost = tokens(sessions[sid]["lines"][line]) + 1 + (0 if sid in kept else 12)
        if used + cost <= budget:
            kept.setdefault(sid, []).append(line)
            used += cost
        if used >= budget - 5:
            break
    score_of = {unit: float(scores[i]) for i, unit in enumerate(units)}
    while kept and tokens(render(sessions, kept)) > budget:
        worst = min((score_of[(s, l)], s, l) for s, ls in kept.items() for l in ls)
        kept[worst[1]].remove(worst[2])
        if not kept[worst[1]]:
            del kept[worst[1]]
    return render(sessions, kept)


def stage_contexts(args, fams):
    """The full, bm25 and cpcq arms' memory for every evaluation episode with a history, own and pool."""
    import numpy as np

    from integrations.lmev2.contexts import BM25, CPCIndex, words

    sessions, visible = sessions_of(args, fams)
    units = [(sid, i) for sid, s in enumerate(sessions) for i in range(len(s["lines"]))]
    texts = [sessions[sid]["lines"][i] for sid, i in units]
    unit_sid = np.array([sid for sid, _ in units])
    import yaml

    queries = {}
    for family in fams:
        for episode in family["order"]:
            if visible.get((family["id"], episode)):
                spec = yaml.safe_load(open(family["dir"] / episode / "task.yaml", encoding="utf-8"))
                queries[(family["id"], episode)] = spec["prompt"]["text"]
    print(f"{len(sessions)} sessions, {len(units)} record lines, {sum(tokens(t) for t in texts)} tokens; "
          f"{len(queries)} evaluation episodes with a history", flush=True)
    ranked = {}
    t0 = time.time()
    bm25 = BM25([words(t) for t in texts])
    ranked["bm25"] = {key: bm25.scores(words(q)) for key, q in queries.items()}
    print(f"bm25 in {time.time() - t0:.0f}s", flush=True)
    if "cpcq" in args.rankers.split(","):
        t0 = time.time()
        from integrations.cpctrain.train import local_path

        base = local_path(args.cpcq_base, args.cpcq_cache)
        cpc_units = [{"t": int(sid), "s": -1, "text": text} for (sid, _), text in zip(units, texts)]
        index = CPCIndex(cpc_units, base_model=base, tokenizer_id=base,
                         lora_id=str(Path(args.cpcq_adapter) / "final"))
        ranked["cpcq"] = {key: index.scores(q) for key, q in queries.items()}
        del index
        gc.collect()
        print(f"cpcq in {time.time() - t0:.0f}s", flush=True)
    out = args.out / "contexts.jsonl"
    out.unlink(missing_ok=True)
    for (fid, episode), query in queries.items():
        own = visible[(fid, episode)]
        others = [sid for sid, s in enumerate(sessions) if s["family"] != fid]
        full = render(sessions, {sid: list(range(len(sessions[sid]["lines"]))) for sid in own})
        rows = [("own", "full", full if tokens(full) <= FULL_MAX else None)]
        for cond, allowed in (("own", own), ("pool", others + own)):
            mask = np.isin(unit_sid, allowed)
            for arm in ranked:
                # pool order: other families' sessions first, then the episode's own (render sorts by id, so
                # renumber through a reordered view)
                view = [sessions[sid] for sid in allowed]
                remap = {sid: k for k, sid in enumerate(allowed)}
                sub_units = [(remap[int(unit_sid[i])], units[i][1]) for i in np.flatnonzero(mask)]
                sub_scores = ranked[arm][(fid, episode)][mask]
                rows.append((cond, arm, pack(view, sub_units, sub_scores, BUDGET)))
        for cond, arm, memory in rows:
            append(out, {"family": fid, "episode": episode, "cond": cond, "arm": arm, "memory": memory,
                         "memory_tokens": tokens(memory) if memory is not None else None,
                         "history_tokens": tokens(full), "history_sessions": len(own)})
    print(f"contexts -> {out}", flush=True)


def stage_write(args, fams, endpoint):
    """The llm arm: the acting model rewrites a memory after each session of the episode's own history."""
    sessions, visible = sessions_of(args, fams)
    out = args.out / "contexts.jsonl"
    done = {(r["family"], r["episode"]) for r in jl(out) if r["arm"] == "llm"}
    cache = {}  # tuple of session ids -> memory after them (episodes sharing a checkpoint share the memory)
    for (fid, episode), own in visible.items():
        if not own or (fid, episode) in done:
            continue
        memory, calls, used_in, used_out = "(empty)", 0, 0, 0
        for k in range(len(own)):
            key = tuple(own[:k + 1])
            if key in cache:
                memory, c, i, o = cache[key]
                calls, used_in, used_out = c, i, o
                continue
            session = render(sessions, {own[k]: list(range(len(sessions[own[k]]["lines"])))})
            if tokens(session) > 20000:  # keep the writer's prompt within the endpoint: head and tail
                lines = session.splitlines()
                session = "\n".join(lines[:len(lines) * 2 // 3][:400] + ["[...]"] + lines[-150:])
            reply = endpoint.chat(WRITER.format(budget=BUDGET, memory=memory, session=session))
            calls += 1
            used_in += reply["prompt_tokens"]
            used_out += reply["completion_tokens"]
            memory = reply["text"] or memory
            while tokens(memory) > BUDGET:
                memory = "\n".join(memory.splitlines()[:-1])
            cache[key] = (memory, calls, used_in, used_out)
        append(out, {"family": fid, "episode": episode, "cond": "own", "arm": "llm", "memory": memory,
                     "memory_tokens": tokens(memory), "history_sessions": len(own), "writer_calls": calls,
                     "writer_input_tokens": used_in, "writer_output_tokens": used_out})
        print(f"llm memory {fid}/{episode}: {calls} writer calls, {tokens(memory)} tokens", flush=True)


# ---------------------------------------------------------------- stages that run episodes

def stage_base(args, fams, endpoint):
    out = args.out / "base.jsonl"
    done = {(r["family"], r["episode"]) for r in jl(out) if not r.get("error")}
    for family in fams:
        for episode in family["order"]:
            if family["roles"][episode] == "control" or (family["id"], episode) in done:
                continue
            row = {"family": family["id"], "episode": episode, "role": family["roles"][episode], "cond": "own",
                   "arm": "none", "memory_tokens": 0}
            try:
                row.update(run_episode(args.pastbench, family, episode, "", INTRO, endpoint,
                                       args.out / "traces" / "none", args.wall_scale))
                row["error"] = ""
            except Exception as caught:  # logged, the stage goes on
                row["error"] = f"{type(caught).__name__}: {caught}"[:300]
            append(out, row)
            print(f"base {family['id']}/{episode} ({row['role']}): completion {row.get('completion')} "
                  f"native {row.get('native')} turns {row.get('turns')} {row.get('wall_s')}s {row['error']}",
                  flush=True)


def stage_arms(args, fams, endpoint):
    out = args.out / "runs.jsonl"
    by_id = {f["id"]: f for f in fams}
    done = {(r["family"], r["episode"], r["cond"], r["arm"]) for r in jl(out) if not r.get("error")}
    results = {}  # (family, episode, md5 of memory) -> result: identical memory, identical greedy run
    for r in jl(out):
        if not r.get("error"):
            results[(r["family"], r["episode"], r["memory_md5"])] = r
    for ctx in jl(args.out / "contexts.jsonl"):
        key = (ctx["family"], ctx["episode"], ctx["cond"], ctx["arm"])
        if key in done or ctx["family"] not in by_id:
            continue
        row = {"family": ctx["family"], "episode": ctx["episode"], "role": "evaluation", "cond": ctx["cond"],
               "arm": ctx["arm"], "memory_tokens": ctx["memory_tokens"],
               "history_tokens": ctx.get("history_tokens"), "history_sessions": ctx.get("history_sessions")}
        for extra in ("writer_calls", "writer_input_tokens", "writer_output_tokens"):
            if extra in ctx:
                row[extra] = ctx[extra]
        if ctx["memory"] is None:
            row.update({"error": "", "skipped": f"history over {FULL_MAX} tokens", "memory_md5": ""})
            append(out, row)
            continue
        digest = hashlib.md5(ctx["memory"].encode()).hexdigest()
        row["memory_md5"] = digest
        cached = results.get((ctx["family"], ctx["episode"], digest))
        if cached:
            row.update({k: cached.get(k) for k in ("completion", "native", "task_score_native", "turns",
                                                   "input_tokens", "output_tokens", "wall_s", "trace",
                                                   "context_full")})
            row.update({"error": "", "same_as": f"{cached['cond']}/{cached['arm']}"})
        else:
            try:
                row.update(run_episode(args.pastbench, by_id[ctx["family"]], ctx["episode"], ctx["memory"],
                                       LLM_INTRO if ctx["arm"] == "llm" else INTRO, endpoint,
                                       args.out / "traces" / f"{ctx['cond']}_{ctx['arm']}", args.wall_scale))
                row["error"] = ""
                results[(ctx["family"], ctx["episode"], digest)] = row
            except Exception as caught:
                row["error"] = f"{type(caught).__name__}: {caught}"[:300]
        append(out, row)
        print(f"{ctx['cond']}/{ctx['arm']} {ctx['family']}/{ctx['episode']}: completion {row.get('completion')} "
              f"memory {ctx['memory_tokens']} tok {row.get('same_as', '')} {row['error']}", flush=True)


# ---------------------------------------------------------------- summary

def median(values: list[float]) -> float:
    return values[len(values) // 2] if values else 0.0


def sign_p(wins: int, losses: int) -> float:
    n = wins + losses
    if n == 0:
        return 1.0
    k = min(wins, losses)
    return min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n)


def paired(a: list[float], b: list[float], seed: int = 0) -> str:
    diffs = [x - y for x, y in zip(a, b)]
    if not diffs:
        return "n 0"
    rng = random.Random(seed)
    means = sorted(sum(rng.choice(diffs) for _ in diffs) / len(diffs) for _ in range(5000))
    wins, losses = sum(d > 1e-9 for d in diffs), sum(d < -1e-9 for d in diffs)
    return (f"n {len(diffs):3d}  {100 * sum(diffs) / len(diffs):+6.1f}  [{100 * means[124]:+6.1f}, "
            f"{100 * means[4874]:+6.1f}]  wins {wins:3d} losses {losses:3d}  sign p {sign_p(wins, losses):.3f}")


def stage_summary(args, fams):
    base = {(r["family"], r["episode"]): r for r in jl(args.out / "base.jsonl") if not r.get("error")}
    runs = [r for r in jl(args.out / "runs.jsonl") if not r.get("error") and not r.get("skipped")]
    _, visible = sessions_of(args, fams)
    score = {}
    for (fid, episode), own in visible.items():
        if own and (fid, episode) in base:
            score[(fid, episode, "own", "none")] = base[(fid, episode)]
            score[(fid, episode, "pool", "none")] = base[(fid, episode)]
    for r in runs:
        score[(r["family"], r["episode"], r["cond"], r["arm"])] = r
    episodes = sorted({(f, e) for f, e, _, _ in score})
    sizes = sorted(r.get("history_tokens") or 0 for r in runs if r["cond"] == "own" and r["arm"] == "bm25")
    arms = [("own", "none"), ("own", "full"), ("own", "bm25"), ("own", "cpcq"), ("own", "llm"),
            ("pool", "bm25"), ("pool", "cpcq")]
    lines = ["PAST-Bench evaluation episodes with a history; acting model Qwen3.5-9B (greedy, thinking off), one run "
             "each; memory budget 4,000 cl100k tokens; no LLM judge",
             f"evaluation episodes with a non-empty history: {len(episodes)} "
             f"(pilot {sum(f in PILOT for f, _ in episodes)}, held-out {sum(f not in PILOT for f, _ in episodes)})",
             f"own history size, cl100k tokens: median {median(sizes):.0f}, max {max(sizes, default=0)}"]
    for metric in ("completion", "native"):
        for subset, keep in (("all", lambda f: True), ("held-out", lambda f: f not in PILOT),
                             ("pilot", lambda f: f in PILOT)):
            chosen = [(f, e) for f, e in episodes if keep(f)]
            lines.append(f"\n=== {metric} (x100), {subset} ===")
            lines.append(f"{'arm':12s} {'n':>4s} {'mean':>6s} {'memory tok':>10s} {'input tok':>10s} {'turns':>6s} {'ctx full':>8s}")
            for cond, arm in arms:
                have = [score[(f, e, cond, arm)] for f, e in chosen if (f, e, cond, arm) in score]
                if not have:
                    continue
                mean = 100 * sum(r[metric] for r in have) / len(have)
                lines.append(f"{cond + '/' + arm:12s} {len(have):4d} {mean:6.1f} "
                             f"{sum(r.get('memory_tokens') or 0 for r in have) / len(have):10.0f} "
                             f"{sum(r.get('input_tokens') or 0 for r in have) / len(have):10.0f} "
                             f"{sum(r.get('turns') or 0 for r in have) / len(have):6.1f} "
                             f"{sum(r.get('context_full') or 0 for r in have):8d}")
            lines.append("paired (points, 95% bootstrap CI, exact sign test):")
            for (ca, aa), (cb, ab) in ((("own", "cpcq"), ("own", "bm25")), (("pool", "cpcq"), ("pool", "bm25")),
                                       (("own", "cpcq"), ("own", "none")), (("own", "bm25"), ("own", "none")),
                                       (("own", "full"), ("own", "none")), (("own", "llm"), ("own", "none")),
                                       (("own", "cpcq"), ("own", "full")), (("own", "cpcq"), ("own", "llm")),
                                       (("pool", "cpcq"), ("own", "cpcq")), (("pool", "bm25"), ("own", "bm25"))):
                both = [(f, e) for f, e in chosen if (f, e, ca, aa) in score and (f, e, cb, ab) in score]
                lines.append(f"  {ca}/{aa} vs {cb}/{ab}: " + paired(
                    [score[(f, e, ca, aa)][metric] for f, e in both], [score[(f, e, cb, ab)][metric] for f, e in both]))
    writer = [r for r in runs if r["arm"] == "llm"]
    if writer:
        lines.append(f"\nllm arm writer cost per episode: {sum(r.get('writer_calls', 0) for r in writer) / len(writer):.1f} "
                     f"calls, {sum(r.get('writer_input_tokens', 0) for r in writer) / len(writer):.0f} input tokens, "
                     f"{sum(r.get('writer_output_tokens', 0) for r in writer) / len(writer):.0f} output tokens")
    lines.append("\nby family (completion x100; own none / full / bm25 / cpcq / llm; pool bm25 / cpcq):")
    for family in sorted({f for f, _ in episodes}):
        cells = []
        for cond, arm in arms:
            have = [score[(f, e, cond, arm)]["completion"] for f, e in episodes if f == family and (f, e, cond, arm) in score]
            cells.append(f"{100 * sum(have) / len(have):5.1f}" if have else "    -")
        lines.append(f"  {family:40s} " + " ".join(cells))
    text = "\n".join(lines)
    (args.out / "summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


# ---------------------------------------------------------------- native sequential condition

NATIVE_ARMS = ("bm25", "cpcq", "llm")


def native_visible(family: dict) -> dict[str, list[str]]:
    """The native condition: each arm runs a family's non-control episodes in order and builds its own history.
    An episode sees the history_plan's sessions (evaluation episodes, as in histories()); any other non-control
    episode sees every non-control episode before it."""
    order = family["order"]
    learnable = [e for e in order if family["roles"][e] != "control"]
    plan = histories(family)
    return {e: plan.get(e, [x for x in learnable if order.index(x) < order.index(e)]) for e in learnable}


def native_state(args, fams):
    """(arm, family) -> the next episode to run, and each arm's sessions so far."""
    runs = jl(args.out / "native_runs.jsonl")
    done = {(r["arm"], r["family"], r["episode"]): r for r in runs if not r.get("error")}
    failures = {}
    for r in runs:
        if r.get("error"):
            failures[(r["arm"], r["family"], r["episode"])] = failures.get((r["arm"], r["family"], r["episode"]), 0) + 1
    nxt = {}
    for family in fams:
        learnable = [e for e in family["order"] if family["roles"][e] != "control"]
        for arm in NATIVE_ARMS:
            for episode in learnable:
                key = (arm, family["id"], episode)
                if key not in done and failures.get(key, 0) < 2:  # two failed attempts: left out, no session
                    nxt[(arm, family["id"])] = episode
                    break
    return done, nxt


def native_sessions(args, family: dict, arm: str, done: dict, seen: list[str]) -> list[dict]:
    """The arm's own visible sessions: the home fixture, then its runs of the seen episodes, oldest first."""
    if not seen:
        return []
    sessions = [{**item, "family": family["id"], "episode": "home"} for item in home_sessions(args.pastbench, family["home"])]
    for episode in seen:
        row = done.get((arm, family["id"], episode))
        if row and row.get("trace"):
            sessions.append({"family": family["id"], "episode": episode, "source": "earlier chat session",
                             "lines": trace_lines(Path(row["trace"]))})
    return sessions


def stage_native_contexts(args, fams):
    """The bm25 and cpcq arms' memory for each family's next episode, over that arm's own sessions."""
    import numpy as np
    import yaml

    from integrations.lmev2.contexts import BM25, CPCIndex, words

    out = args.out / "native_contexts.jsonl"
    have = {(r["arm"], r["family"], r["episode"]) for r in jl(out)}
    done, nxt = native_state(args, fams)
    by_id = {f["id"]: f for f in fams}
    jobs = []  # (arm, family, episode, sessions, query)
    for (arm, fid), episode in nxt.items():
        if arm not in ("bm25", "cpcq") or (arm, fid, episode) in have:
            continue
        family = by_id[fid]
        sessions = native_sessions(args, family, arm, done, native_visible(family)[episode])
        query = yaml.safe_load(open(family["dir"] / episode / "task.yaml", encoding="utf-8"))["prompt"]["text"]
        jobs.append((arm, fid, episode, sessions, query))
    scored = {}
    cpc_jobs = [j for j in jobs if j[0] == "cpcq" and j[3]]
    if cpc_jobs:
        from integrations.cpctrain.train import local_path

        base = local_path(args.cpcq_base, args.cpcq_cache)
        cpc_units, spans = [], []
        for k, (_, _, _, sessions, _) in enumerate(cpc_jobs):
            start = len(cpc_units)
            for sid, session in enumerate(sessions):
                cpc_units += [{"t": len(spans) * 1000 + sid, "s": -1, "text": line} for line in session["lines"]]
            spans.append((start, len(cpc_units)))
        index = CPCIndex(cpc_units, base_model=base, tokenizer_id=base, lora_id=str(Path(args.cpcq_adapter) / "final"))
        for (arm, fid, episode, _, query), (a, b) in zip(cpc_jobs, spans):
            scored[(arm, fid, episode)] = index.scores(query)[a:b]
        del index
        gc.collect()
    for arm, fid, episode, sessions, query in jobs:
        units = [(sid, i) for sid, s in enumerate(sessions) for i in range(len(s["lines"]))]
        if not units:
            memory = ""
        else:
            if arm == "bm25":
                scores = BM25([words(sessions[sid]["lines"][i]) for sid, i in units]).scores(words(query))
            else:
                scores = scored[(arm, fid, episode)]
            memory = pack(sessions, units, np.asarray(scores), BUDGET)
        append(out, {"arm": arm, "family": fid, "episode": episode, "memory": memory,
                     "memory_tokens": tokens(memory), "history_sessions": len(sessions)})
    print(f"native contexts: {len(jobs)} written", flush=True)


def stage_native_run(args, fams, endpoint):
    """Each arm's next episode in every family, with its memory (bm25, cpcq: native_contexts; llm: the acting model
    rewrites its notes after each of the arm's own visible sessions)."""
    done, nxt = native_state(args, fams)
    contexts = {(r["arm"], r["family"], r["episode"]): r for r in jl(args.out / "native_contexts.jsonl")}
    notes_path = args.out / "native_llm_notes.jsonl"
    notes = {tuple(r["key"]): r for r in jl(notes_path)}  # (family, episodes seen...) -> memory after them
    by_id = {f["id"]: f for f in fams}
    out = args.out / "native_runs.jsonl"
    count = 0
    for (arm, fid), episode in sorted(nxt.items()):
        family = by_id[fid]
        seen = native_visible(family)[episode]
        row = {"arm": arm, "family": fid, "episode": episode, "role": family["roles"][episode],
               "history_sessions": len(seen)}
        if arm in ("bm25", "cpcq"):
            ctx = contexts.get((arm, fid, episode))
            if ctx is None:
                continue
            memory = ctx["memory"]
        else:
            sessions = native_sessions(args, family, arm, done, seen)
            memory, calls, used_in, used_out = "", 0, 0, 0
            if sessions:
                memory = "(empty)"
                for k in range(len(sessions)):
                    key = (fid, arm, *[s["episode"] + ":" + str(len(s["lines"])) for s in sessions[:k + 1]])
                    if key in notes:
                        memory = notes[key]["memory"]
                        continue
                    session = render(sessions, {k: list(range(len(sessions[k]["lines"])))})
                    if tokens(session) > 20000:
                        lines = session.splitlines()
                        session = "\n".join(lines[:len(lines) * 2 // 3][:400] + ["[...]"] + lines[-150:])
                    reply = endpoint.chat(WRITER.format(budget=BUDGET, memory=memory, session=session))
                    calls += 1
                    used_in += reply["prompt_tokens"]
                    used_out += reply["completion_tokens"]
                    memory = reply["text"] or memory
                    while tokens(memory) > BUDGET:
                        memory = "\n".join(memory.splitlines()[:-1])
                    notes[key] = {"key": list(key), "memory": memory}
                    append(notes_path, notes[key])
            row.update(writer_calls=calls, writer_input_tokens=used_in, writer_output_tokens=used_out)
        row["memory_tokens"] = tokens(memory)
        try:
            row.update(run_episode(args.pastbench, family, episode, memory,
                                   LLM_INTRO if arm == "llm" else INTRO, endpoint,
                                   args.out / "traces" / f"native_{arm}", args.wall_scale))
            row["error"] = ""
        except Exception as caught:
            row["error"] = f"{type(caught).__name__}: {caught}"[:300]
        append(out, row)
        count += 1
        print(f"native/{arm} {fid}/{episode}: completion {row.get('completion')} memory {row['memory_tokens']} tok "
              f"{row['error']}", flush=True)
    print(f"native run: {count} episodes", flush=True)


def stage_native_status(args, fams):
    _, nxt = native_state(args, fams)
    print(f"NATIVE_PENDING {len(nxt)}", flush=True)


def stage_native_summary(args, fams):
    base = {(r["family"], r["episode"]): r for r in jl(args.out / "base.jsonl") if not r.get("error")}
    done, _ = native_state(args, fams)
    plans = {f["id"]: histories(f) for f in fams}
    roles = {(f["id"], e): f["roles"][e] for f in fams for e in f["order"]}
    # the scored set: evaluation episodes with a non-empty history (as in the checkpoint summary)
    episodes = sorted((fid, e) for fid, plan in plans.items() for e, seen in plan.items()
                      if roles.get((fid, e)) == "evaluation" and seen)
    score = {}
    for (fid, e) in episodes:
        if (fid, e) in base:
            score[(fid, e, "none")] = base[(fid, e)]
        for arm in NATIVE_ARMS:
            r = done.get((arm, fid, e))
            if r and r.get("completion") is not None:
                score[(fid, e, arm)] = r
    arms = ("none",) + NATIVE_ARMS
    lines = ["PAST-Bench native sequential condition: each arm runs every family's non-control episodes in order and "
             "builds its own history (bm25, cpcq@4b at 4,000 cl100k tokens; llm = notes the 9B rewrites after each "
             "of its own sessions; none = the no-memory runs). Scored: evaluation episodes with a history; acting "
             "model Qwen3.5-9B greedy, one run each, judge off",
             "episodes run: " + ", ".join(f"{a} {sum(1 for k in done if k[0] == a)}" for a in NATIVE_ARMS)]
    for metric in ("completion", "native"):
        for subset, keep in (("all", lambda f: True), ("held-out", lambda f: f not in PILOT),
                             ("pilot", lambda f: f in PILOT)):
            chosen = [(f, e) for f, e in episodes if keep(f)]
            lines.append(f"\n=== {metric} (x100), {subset} ===")
            lines.append(f"{'arm':8s} {'n':>4s} {'mean':>6s} {'memory tok':>10s} {'input tok':>10s} {'turns':>6s}")
            for arm in arms:
                have = [score[(f, e, arm)] for f, e in chosen if (f, e, arm) in score]
                if have:
                    lines.append(f"{arm:8s} {len(have):4d} {100 * sum(r[metric] for r in have) / len(have):6.1f} "
                                 f"{sum(r.get('memory_tokens') or 0 for r in have) / len(have):10.0f} "
                                 f"{sum(r.get('input_tokens') or 0 for r in have) / len(have):10.0f} "
                                 f"{sum(r.get('turns') or 0 for r in have) / len(have):6.1f}")
            lines.append("paired (points, 95% bootstrap CI, exact sign test):")
            for a, b in (("cpcq", "bm25"), ("cpcq", "none"), ("bm25", "none"), ("llm", "none"), ("cpcq", "llm")):
                both = [(f, e) for f, e in chosen if (f, e, a) in score and (f, e, b) in score]
                lines.append(f"  {a} vs {b}: " + paired([score[(f, e, a)][metric] for f, e in both],
                                                        [score[(f, e, b)][metric] for f, e in both]))
    writer = [r for k, r in done.items() if k[0] == "llm"]
    if writer:
        lines.append(f"\nllm arm writer cost per episode: {sum(r.get('writer_calls', 0) for r in writer) / len(writer):.1f} "
                     f"calls, {sum(r.get('writer_input_tokens', 0) for r in writer) / len(writer):.0f} input tokens")
    lines.append("\nby family (completion x100; none / bm25 / cpcq / llm):")
    for family in sorted({f for f, _ in episodes}):
        cells = []
        for arm in arms:
            have = [score[(f, e, arm)]["completion"] for f, e in episodes if f == family and (f, e, arm) in score]
            cells.append(f"{100 * sum(have) / len(have):5.1f}" if have else "    -")
        lines.append(f"  {family:40s} " + " ".join(cells))
    text = "\n".join(lines)
    (args.out / "native_summary.txt").write_text(text + "\n", encoding="utf-8")
    print(text)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=("base", "contexts", "write", "arms", "summary", "native_contexts",
                                          "native_run", "native_status", "native_summary"))
    parser.add_argument("--out", type=Path, default=Path("logs_pastbench"))
    parser.add_argument("--pastbench", type=Path, default=Path("third_party/PAST-Bench"))
    parser.add_argument("--families", default="", help="comma-separated family ids (default: all 26)")
    parser.add_argument("--port", type=int, default=8011)
    parser.add_argument("--wall-scale", type=float, default=3.0,
                        help="every arm's wall limit = the task's timeout times this (a local 9B is slower than "
                             "the benchmark's API models; the turn limit is unchanged)")
    parser.add_argument("--rankers", default="bm25,cpcq", help="contexts: the ranked arms")
    parser.add_argument("--serve", default="integrations.pastbench.serve", help="the endpoint's module")
    parser.add_argument("--cpcq-base", default="Qwen/Qwen3-Embedding-4B")
    parser.add_argument("--cpcq-adapter", default="logs_lmev2/budget/cpctrain/qwen3-emb-4b")
    parser.add_argument("--cpcq-cache", default=None)
    args = parser.parse_args()
    args.pastbench = args.pastbench.resolve()
    args.out = args.out.resolve()
    args.out.mkdir(parents=True, exist_ok=True)
    if not Path(args.cpcq_adapter).is_absolute():
        args.cpcq_adapter = str(Path(args.cpcq_adapter).resolve())
    sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
    sys.path.insert(0, str(args.pastbench / "src"))
    os.chdir(args.pastbench)  # mock services and fixtures are addressed from the benchmark's root
    fams = families(args.pastbench / "self-evolve-tasks-v2", [f for f in args.families.split(",") if f] or None)
    if args.stage in ("base", "write", "arms", "native_run"):
        endpoint = Endpoint(args.port, args.serve)
        try:
            {"base": stage_base, "write": stage_write, "arms": stage_arms,
             "native_run": stage_native_run}[args.stage](args, fams, endpoint)
        finally:
            endpoint.close()
    elif args.stage == "contexts":
        stage_contexts(args, fams)
    elif args.stage in ("native_contexts", "native_status", "native_summary"):
        {"native_contexts": stage_native_contexts, "native_status": stage_native_status,
         "native_summary": stage_native_summary}[args.stage](args, fams)
    else:
        stage_summary(args, fams)


if __name__ == "__main__":
    main()
