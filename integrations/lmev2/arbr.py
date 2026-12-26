"""AgentRunbook-R, LongMemEval-V2's own retrieval baseline, as a matched-input arm on Small (always_on_evaluation.tex,
"Retrieval scaling": run CPC-Mem, same-layout BM25 and a matched-input AgentRunbook-R baseline on the same text view).

The method is the official code (third_party/lmev2/memory_modules/agentrunbook_r.py at the pinned commit, with the
settings of evaluation/memory_configs/agentrunbook_r.json): per trajectory, a raw-state pool (slices of radius 1),
an event pool (one controller call per state transition) and a procedure note and a hint note (one call); per
question, the controller writes up to 5 raw-state queries, an event query and a note query, and each pool is
searched by embedding. Only its model clients are replaced, by local ones behind caches:

    controller  Qwen/Qwen3.5-9B (the official config's controller), greedy, thinking off, at most 2048 new tokens
                (the config: temperature 0.6, thinking on, 8192); text only: image parts are dropped (the reader
                of every arm here is text only, and the screenshots are not on this server)
    embedder    Qwen/Qwen3-Embedding-4B, last-token pooling, 4096 input tokens (the config: Qwen3-Embedding-8B,
                which is not in the server's offline cache)

The 9B and the 4B do not fit on GPU 1 together, so the run has three passes over the same code, each resumable:
    --phase llm     the 9B answers every controller call (cached by request); embeddings are recorded, a
                    placeholder is returned
    --phase embed   the 4B embeds every recorded text (cached by text)
    --phase final   everything again from the caches (a missing entry is an error), and the contexts are written
Controller requests do not depend on embeddings (ingestion prompts depend on the trajectory, the query prompt on the
pool's notes and titles), so the final pass makes the same requests as the first.

Contexts (--out/contexts.jsonl): the method's context items in its order, text only, concatenated as the official
harness does (build_messages), cut to whole items within each budget (the harness's truncate_memory_context, counted
in cl100k tokens like every other arm here), with the untruncated size. read.py reads them (rows carry "memory").
Cost (--out/cost.json): controller calls, prompt and output tokens and GPU seconds for ingestion and per query,
embedded texts and tokens.

    python -m integrations.lmev2.arbr --phase llm --out logs_lmev2/arbr
"""

import argparse
import hashlib
import json
import shutil
import sys
import time
import types
from pathlib import Path

import numpy as np

from integrations.amabench.data import count_tokens
from integrations.lmev2.contexts import answer_phrases, phrases_present
from integrations.lmev2.data import load_haystack, load_questions, stream_trajectories

CONTROLLER = "Qwen/Qwen3.5-9B"
EMBEDDER = "Qwen/Qwen3-Embedding-4B"
MAX_PROMPT = 40000  # Qwen tokens; a longer controller prompt raises (the method then retries with trees cut)
MAX_NEW = 2048
DIM = 2560  # Qwen3-Embedding-4B


def text_of(content) -> str:
    if isinstance(content, str):
        return content
    return "\n".join(part.get("text", "") for part in content or [] if isinstance(part, dict)
                     and part.get("type") == "text")


def chat_key(messages: list[dict], max_tokens: int) -> str:
    flat = [{"role": m["role"], "content": text_of(m.get("content"))} for m in messages]
    return hashlib.sha256(json.dumps([flat, min(max_tokens, MAX_NEW)], ensure_ascii=False).encode()).hexdigest()


def text_key(text: str) -> str:
    return hashlib.sha256(text.encode()).hexdigest()


class Store:
    """Controller replies and embeddings, appended to files so every pass can resume."""

    def __init__(self, out: Path, phase: str):
        self.phase, self.out = phase, out
        self.chat_path, self.pending_path = out / "chat.jsonl", out / "pending.jsonl"
        self.chat = {}
        if self.chat_path.exists():
            for line in self.chat_path.open(encoding="utf-8"):
                r = json.loads(line)
                self.chat[r["key"]] = r
        self.vectors = {}
        for shard in sorted(out.glob("emb_*.npz")):
            data = np.load(shard)
            for k, v in zip(data["keys"], data["vectors"]):
                self.vectors[str(k)] = v
        self.pending = set()
        if self.pending_path.exists():
            self.pending = {json.loads(line)["key"] for line in self.pending_path.open(encoding="utf-8")}
        self.model = None
        self.log = []  # (kind, prompt tokens, output tokens, seconds) of calls made or replayed, for the cost

    def generate(self, messages: list[dict], max_tokens: int) -> str:
        key = chat_key(messages, max_tokens)
        if key in self.chat:
            r = self.chat[key]
        elif self.phase != "llm":
            raise RuntimeError(f"controller request {key[:12]} not in the cache (phase {self.phase})")
        else:
            if self.model is None:
                from integrations.amabench.local import Model

                self.model = Model()
            tok, torch = self.model.tok, self.model.torch
            text = tok.apply_chat_template([{"role": m["role"], "content": text_of(m.get("content"))}
                                            for m in messages], tokenize=False, add_generation_prompt=True,
                                           enable_thinking=False)
            enc = tok(text, return_tensors="pt", add_special_tokens=False)
            n = enc["input_ids"].shape[1]
            r = {"key": key, "prompt_tokens": n, "output_tokens": 0, "seconds": 0.0, "text": "", "error": ""}
            if n > MAX_PROMPT:
                r["error"] = f"prompt of {n} tokens exceeds {MAX_PROMPT}"
            else:
                t0 = time.time()
                try:
                    with torch.inference_mode():
                        gen = self.model.model.generate(**enc.to("cuda:0"), max_new_tokens=min(max_tokens, MAX_NEW),
                                                        do_sample=False, pad_token_id=tok.eos_token_id)
                    ids = gen[0, n:]
                    reply = tok.decode(ids, skip_special_tokens=True)
                    r.update(text=reply.split("</think>", 1)[-1].strip(), output_tokens=int(len(ids)))
                except torch.cuda.OutOfMemoryError as caught:
                    torch.cuda.empty_cache()
                    r["error"] = f"OutOfMemoryError: {caught}"[:200]
                r["seconds"] = round(time.time() - t0, 2)
            self.chat[key] = r
            with self.chat_path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(r, ensure_ascii=False) + "\n")
        # a request over the prompt limit is rejected unprocessed (as a server would): counted apart, not as input
        self.log.append(("rejected", 0, 0, 0.0) if r["error"].startswith("prompt of") else
                        ("chat", r["prompt_tokens"], r["output_tokens"], r["seconds"]))
        if r["error"]:
            raise RuntimeError(r["error"])
        return r["text"]

    def embed(self, texts: list[str]) -> list[list[float]]:
        out = []
        for text in texts:
            key = text_key(text)
            if key in self.vectors:
                out.append(self.vectors[key].tolist())
                continue
            if self.phase == "final":
                raise RuntimeError(f"embedding {key[:12]} not in the cache")
            if key not in self.pending:
                self.pending.add(key)
                with self.pending_path.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps({"key": key, "text": text}, ensure_ascii=False) + "\n")
            placeholder = np.zeros(DIM, dtype=np.float32)
            placeholder[0] = 1.0
            out.append(placeholder.tolist())
        self.log.append(("embed", len(texts), 0, 0.0))
        return out


def clients(store: Store):
    """Objects with the parts of the OpenAI clients that agentrunbook_r.py calls."""

    def reply(**request):
        text = store.generate(request["messages"], int(request.get("max_tokens") or MAX_NEW))
        message = types.SimpleNamespace(content=text, reasoning=None, reasoning_content=None)
        return types.SimpleNamespace(choices=[types.SimpleNamespace(message=message)])

    async def reply_async(**request):
        return reply(**request)

    def embeddings(**request):
        vectors = store.embed(list(request["input"]))
        return types.SimpleNamespace(data=[types.SimpleNamespace(embedding=v) for v in vectors])

    chat = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=reply)))
    chat_async = types.SimpleNamespace(chat=types.SimpleNamespace(completions=types.SimpleNamespace(create=reply_async)))
    embed = types.SimpleNamespace(embeddings=types.SimpleNamespace(create=embeddings))
    return chat, chat_async, embed


def method(repo: Path, store: Store, workspace: Path, embedder_path: str):
    """An AgentRunbookR with the official settings, local clients, and no screenshot files."""
    if str(repo) not in sys.path:
        sys.path.insert(0, str(repo))
    import importlib.util

    if "agents" not in sys.modules and importlib.util.find_spec("agents") is None:  # stubs stay from domain to domain
        # memory_modules/memory.py imports every method, and the coding-agent ones import the OpenAI Agents SDK
        # (not installed; AgentRunbook-R does not use it): stand-in modules whose names are placeholder classes.
        # Dunder names stay missing: code that walks sys.modules reads __file__ etc. and must not get a class
        def placeholder(attr):
            if attr.startswith("__"):
                raise AttributeError(attr)
            return type(attr, (), {"__class_getitem__": classmethod(lambda cls, item: cls)})

        for name in ("agents", "agents.editor"):
            stub = types.ModuleType(name)
            stub.__getattr__ = placeholder
            sys.modules[name] = stub
    import memory_modules.memory  # noqa: F401  (first, as the harness does: it imports every method)
    from memory_modules import agentrunbook_r as arb
    from memory_modules import trajectory_store

    def resolve(value, root):
        return Path(value)

    def materialize(prepared, trajectory_dir):
        trajectory_store.save_json(trajectory_dir / "trajectory.json", prepared.simplified)

    trajectory_store.resolve_screenshot_source = resolve
    arb.materialize_prepared_trajectory = materialize
    arb._to_data_url = lambda path: "data:image/png;base64,"
    config = json.loads((repo / "evaluation" / "memory_configs" / "agentrunbook_r.json").read_text())["memory_params"]
    config["embedding_params"]["model"] = embedder_path
    if workspace.exists():
        shutil.rmtree(workspace)
    config.update(workspace_dir=str(workspace), trajectories_root_dir=str(workspace), trajectory_pool_root=None)
    memory = arb.AgentRunbookR(config)
    chat, chat_async, embed = clients(store)
    memory._get_controller_client = lambda: chat
    memory._get_async_controller_client = lambda: chat_async
    memory._get_embedding_client = lambda: embed
    return memory


def embed_pending(out: Path, model_path: str) -> None:
    import torch
    from transformers import AutoModel, AutoTokenizer

    have = set()
    for shard in sorted(out.glob("emb_*.npz")):
        have.update(str(k) for k in np.load(shard)["keys"])
    todo = {}
    for line in (out / "pending.jsonl").open(encoding="utf-8"):
        r = json.loads(line)
        if r["key"] not in have:
            todo[r["key"]] = r["text"]
    print(f"embed: {len(todo)} texts to embed ({len(have)} cached)", flush=True)
    if not todo:
        return
    tok = AutoTokenizer.from_pretrained(model_path, padding_side="left")
    model = AutoModel.from_pretrained(model_path, dtype=torch.bfloat16).to("cuda:0").eval()
    items = sorted(todo.items(), key=lambda kv: len(kv[1]))
    keys, vectors, t0, tokens = [], [], time.time(), 0
    shard = len(list(out.glob("emb_*.npz")))
    for start in range(0, len(items), 8):
        batch = items[start:start + 8]
        enc = tok([t for _, t in batch], padding=True, truncation=True, max_length=4096,
                  return_tensors="pt").to("cuda:0")
        tokens += int(enc["attention_mask"].sum())
        with torch.inference_mode():
            hidden = model(**enc).last_hidden_state[:, -1]
        vectors.append(torch.nn.functional.normalize(hidden.float(), dim=-1).cpu().numpy())
        keys += [k for k, _ in batch]
        if len(keys) >= 2000 or start + 8 >= len(items):
            np.savez(out / f"emb_{shard:03d}.npz", keys=np.array(keys), vectors=np.concatenate(vectors))
            shard, keys, vectors = shard + 1, [], []
            print(f"  embedded {start + len(batch)}/{len(items)} {time.time() - t0:.0f}s", flush=True)
    with (out / "embed_cost.jsonl").open("a", encoding="utf-8") as sink:
        sink.write(json.dumps({"texts": len(items), "tokens": tokens, "seconds": round(time.time() - t0, 1)}) + "\n")


def run(args, phase: str) -> None:
    out = Path(args.out)
    store = Store(out, phase)
    questions = load_questions(Path(args.data))
    small = load_haystack(Path(args.data), "small")
    budgets = [int(b) for b in args.budgets.split(",")]
    from integrations.cpctrain.train import local_path

    embedder_path = local_path(args.embedder, args.embedder_cache)
    contexts_path = out / "contexts.jsonl"
    done = set()
    if phase == "final" and contexts_path.exists():
        done = {(r["question_id"], r["budget"]) for r in map(json.loads, contexts_path.open(encoding="utf-8"))
                if not r["error"]}
    cost = {}
    for domain in args.domains.split(","):
        items = sorted((q for q in questions.values() if q["domain"] == domain and not q.get("image")
                        and answer_phrases(q)), key=lambda q: q["id"])
        if args.limit:
            items = items[:args.limit]
        order = small[items[0]["id"]]
        if any(small[q["id"]] != order for q in items):
            raise RuntimeError(f"{domain}: Small questions do not share one haystack")
        if args.limit_trajectories:
            order = order[:args.limit_trajectories]
        memory = method(Path(args.repo), store, out / f"workspace_{domain}", embedder_path)
        found = {t["id"]: t for t in stream_trajectories(Path(args.data), set(order))}
        t0, mark = time.time(), len(store.log)
        for count, tid in enumerate(order, 1):
            memory.insert(found[tid])
            if count % 10 == 0:
                print(f"{phase} {domain}: inserted {count}/{len(order)} {time.time() - t0:.0f}s, "
                      f"{sum(1 for k in store.log[mark:] if k[0] == 'chat')} controller calls", flush=True)
        ingest = store.log[mark:]
        cost[domain] = {"trajectories": len(order), "raw_state_entries": len(memory.raw_state_entries),
                        "event_entries": len(memory.event_entries),
                        "ingest_calls": sum(1 for k in ingest if k[0] == "chat"),
                        "ingest_rejected_calls": sum(1 for k in ingest if k[0] == "rejected"),
                        "ingest_prompt_tokens": sum(k[1] for k in ingest if k[0] == "chat"),
                        "ingest_output_tokens": sum(k[2] for k in ingest if k[0] == "chat"),
                        "ingest_gpu_s": round(sum(k[3] for k in ingest if k[0] == "chat"), 1),
                        "queries": []}
        for q in items:
            if all((q["id"], b) in done for b in budgets):
                continue
            mark = len(store.log)
            row_error = ""
            try:
                context = memory.query(q["question"])
            except Exception as caught:
                context, row_error = [], f"{type(caught).__name__}: {caught}"[:300]
            calls = [k for k in store.log[mark:] if k[0] == "chat"]
            cost[domain]["queries"].append({"question_id": q["id"], "calls": len(calls),
                                            "prompt_tokens": sum(k[1] for k in calls),
                                            "output_tokens": sum(k[2] for k in calls),
                                            "gpu_s": round(sum(k[3] for k in calls), 2)})
            if phase != "final":
                continue
            texts = [item["value"] for item in context if item["type"] == "text"]
            native = count_tokens("".join(texts))
            for budget in budgets:
                kept = len(texts)
                while kept and count_tokens("".join(texts[:kept])) > budget:
                    kept -= 1
                memory_text = "".join(texts[:kept])
                row = {"question_id": q["id"], "domain": domain, "arm": "arbr", "budget": budget,
                       "memory": memory_text, "tokens": count_tokens(memory_text), "native_tokens": native,
                       "items": len(texts), "items_kept": kept, "images_dropped": len(context) - len(texts),
                       "answer_in_context": phrases_present(memory_text, answer_phrases(q)),
                       "query_calls": len(calls), "query_gpu_s": round(sum(k[3] for k in calls), 2),
                       "error": row_error}
                with contexts_path.open("a", encoding="utf-8") as sink:
                    sink.write(json.dumps(row, ensure_ascii=False) + "\n")
        print(f"{phase} {domain}: {len(items)} questions done {time.time() - t0:.0f}s", flush=True)
    (out / f"cost_{phase}.json").write_text(json.dumps(cost, indent=1), encoding="utf-8")
    if phase == "final":
        summary(out)


def summary(out: Path) -> None:
    rows = [r for r in map(json.loads, (out / "contexts.jsonl").open(encoding="utf-8")) if not r["error"]]
    cost = json.loads((out / "cost_llm.json").read_text(encoding="utf-8"))
    embed = [json.loads(line) for line in (out / "embed_cost.jsonl").open(encoding="utf-8")] \
        if (out / "embed_cost.jsonl").exists() else []
    print("AgentRunbook-R (official code; 9B controller greedy, thinking off, text only; Qwen3-Embedding-4B)")
    for domain, c in cost.items():
        q = c["queries"]
        print(f"  {domain}: {c['trajectories']} trajectories, {c['raw_state_entries']} raw-state and "
              f"{c['event_entries']} event entries; ingestion {c['ingest_calls']} controller calls, "
              f"{c['ingest_prompt_tokens']} prompt + {c['ingest_output_tokens']} output tokens, {c['ingest_gpu_s']:.0f} GPU s; "
              f"per query {np.mean([x['calls'] for x in q]):.1f} calls, {np.mean([x['prompt_tokens'] for x in q]):.0f} "
              f"prompt tokens, {np.median([x['gpu_s'] for x in q]):.1f} s median / "
              f"{np.percentile([x['gpu_s'] for x in q], 95):.1f} s p95 of controller time")
    if embed:
        print(f"  embeddings: {sum(e['texts'] for e in embed)} texts, {sum(e['tokens'] for e in embed)} tokens, "
              f"{sum(e['seconds'] for e in embed):.0f} GPU s")
    for budget in sorted({r["budget"] for r in rows}):
        cell = [r for r in rows if r["budget"] == budget]
        present = [r["answer_in_context"] for r in cell if r["answer_in_context"] is not None]
        print(f"  budget {budget}: n {len(cell)}, memory tokens mean {np.mean([r['tokens'] for r in cell]):.0f}, "
              f"untruncated median {np.median([r['native_tokens'] for r in cell]):.0f} "
              f"(p95 {np.percentile([r['native_tokens'] for r in cell], 95):.0f}), cut in "
              f"{100 * np.mean([r['items_kept'] < r['items'] for r in cell]):.0f}%, answer in context "
              f"{100 * np.mean(present):.1f}%")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--phase", required=True, choices=["llm", "embed", "final", "summary"])
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--repo", default="third_party/lmev2")
    parser.add_argument("--out", default="logs_lmev2/arbr")
    parser.add_argument("--budgets", default="16000,32000")
    parser.add_argument("--domains", default="web,enterprise")
    parser.add_argument("--limit", type=int, default=0, help="first N questions of each domain")
    parser.add_argument("--limit-trajectories", type=int, default=0, help="first N trajectories (smoke)")
    parser.add_argument("--embedder", default=EMBEDDER)
    parser.add_argument("--embedder-cache", default=None)
    args = parser.parse_args()
    Path(args.out).mkdir(parents=True, exist_ok=True)
    if args.phase == "embed":
        from integrations.cpctrain.train import local_path

        embed_pending(Path(args.out), local_path(args.embedder, args.embedder_cache))
    elif args.phase == "summary":
        summary(Path(args.out))
    else:
        run(args, args.phase)


if __name__ == "__main__":
    main()
