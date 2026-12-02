"""Replay the receiver of Xie et al. ("Bayes-Sufficient Compression Is Not Enough", NeurIPS 2026) on the
exact receiver inputs they released (github.com/Yydc/Communication, data/<benchmark>/*.jsonl).

Each released record holds the full receiver_input the paper's receiver saw: the local observation, then either
"[No coordination message ...]" (receiver-only) or the stored sender message (multi-agent), then the candidate
lists. We send it with their receiver system prompt to Qwen/Qwen3.5-9B (their receiver), greedy, max 4096 new
tokens, default chat template (thinking on, as their stored outputs imply; the visible answer is the text after
</think>), and score it with their parser, near-miss matcher and exact match (scoring.py).

Output: one JSONL row per record with our prediction and hits next to theirs, and a summary line per file.

    python -m integrations.commbench.replay --data data/commbench/contextbench/qwen-receiver-only.jsonl \
        --out logs/commbench/contextbench_ro.jsonl [--limit N] [--engine vllm|hf]
"""

from __future__ import annotations

import argparse
import json
import os
import time
from collections import defaultdict
from pathlib import Path

from integrations.commbench.scoring import RECEIVER_SYSTEM_PROMPT, score, strip_thinking

MODEL = "Qwen/Qwen3.5-9B"


def load_records(path: Path, dedupe_last: bool, last_n: int | None, history: bool) -> list[dict]:
    rows = [json.loads(line) for line in path.open(encoding="utf-8") if line.strip()]
    if dedupe_last:  # paper_slices "dedupe: last": keep the last record per (instance, step)
        keep = {}
        for row in rows:
            keep[(row["instance_id"], row["step_t"])] = row
        rows = list(keep.values())
    if last_n:
        rows = rows[-last_n:]
    # Their receiver is one conversation per instance (ma_sequential.py: receiver_history gets
    # receiver_input[:2000] and the receiver's reply after every step; reset per instance). The release
    # stores only the current turn, so earlier turns are rebuilt from the stored inputs and replies.
    by_instance: dict[str, list[dict]] = defaultdict(list)
    for row in rows:
        by_instance[row["instance_id"]].append(row)
    for steps in by_instance.values():
        steps.sort(key=lambda r: r["step_t"])
        turns: list[dict] = []
        for row in steps:
            row["_history"] = list(turns) if history else []
            turns += [{"role": "user", "content": row["receiver_input"][:2000]},
                      {"role": "assistant", "content": row["receiver_output"]}]
    return rows


def apply_messages(rows: list[dict], path: Path) -> None:
    """Swap the stored sender message for a new sender's (integrations/commbench/senders.py): one message per
    instance, or per (instance, step). The local observation and the candidate block stay as stored."""
    from integrations.commbench.senders import MESSAGE_HEADER, build_receiver_input, split_receiver_input

    table: dict = {}
    for line in path.open(encoding="utf-8"):
        item = json.loads(line)
        table[(item["instance_id"], item.get("step_t"))] = item["message"]
    for row in rows:
        assert MESSAGE_HEADER in row["receiver_input"], "--messages needs an MA file as --data"
        key = (row["instance_id"], row["step_t"])
        message = table[key] if key in table else table[(row["instance_id"], None)]
        observation, constraint = split_receiver_input(row["receiver_input"])
        row["receiver_input"] = build_receiver_input(observation, message, constraint)


def messages(row: dict) -> list[dict]:
    return [{"role": "system", "content": RECEIVER_SYSTEM_PROMPT}, *row["_history"],
            {"role": "user", "content": row["receiver_input"]}]


def generate_vllm(rows: list[dict], max_new: int, max_len: int) -> list[tuple[str, int, int]]:
    from vllm import LLM, SamplingParams

    llm = LLM(MODEL, dtype="bfloat16", max_model_len=max_len, gpu_memory_utilization=0.85, seed=0)
    params = SamplingParams(temperature=0.0, max_tokens=max_new)
    outs = llm.chat([messages(r) for r in rows], params, use_tqdm=True)
    return [(o.outputs[0].text, len(o.outputs[0].token_ids), len(o.prompt_token_ids)) for o in outs]


def generate_hf_online(rows: list[dict], max_new: int) -> list[tuple[str, int, int]]:
    """Their receiver loop for a new sender: one conversation per instance, built from the receiver's own replies
    (ma_sequential.py: receiver_input[:2000], then the reply without its thinking), steps in order, batch 1."""
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0").eval()
    by_instance: dict[str, list[int]] = defaultdict(list)
    for index, row in enumerate(rows):
        by_instance[row["instance_id"]].append(index)
    results: list[tuple[str, int, int] | None] = [None] * len(rows)
    t0, done = time.time(), 0
    for indices in by_instance.values():
        turns: list[dict] = []
        for i in sorted(indices, key=lambda i: rows[i]["step_t"]):
            rows[i]["_history"] = list(turns)
            prompt = tok.apply_chat_template(messages(rows[i]), tokenize=False, add_generation_prompt=True)
            enc = tok(prompt, return_tensors="pt", add_special_tokens=False).to("cuda:0")
            with torch.inference_mode():
                gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.eos_token_id)
            ids = gen[0, enc["input_ids"].shape[1] :]
            text = tok.decode(ids, skip_special_tokens=True)
            results[i] = (text, len(ids), enc["input_ids"].shape[1])
            # The visible reply, as their engine's reasoning parser returns it: the text after </think>, and nothing
            # when the thinking never closed (hit max_new). Keeping unclosed thinking would put up to 4,096 tokens
            # into every later prompt of the instance (and ran out of GPU memory on one arm).
            visible = strip_thinking(text) if "</think>" in text else ""
            turns += [{"role": "user", "content": rows[i]["receiver_input"][:2000]},
                      {"role": "assistant", "content": visible}]
            done += 1
            if done % 20 == 0:
                peak = torch.cuda.max_memory_allocated() / 2**30
                print(f"{done}/{len(rows)} done, {time.time() - t0:.0f}s, peak {peak:.1f} GiB", flush=True)
    return results  # type: ignore[return-value]


def generate_hf(rows: list[dict], max_new: int, batch: int) -> list[tuple[str, int, int]]:
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tok = AutoTokenizer.from_pretrained(MODEL)
    tok.padding_side = "left"
    if tok.pad_token is None:
        tok.pad_token = tok.eos_token
    model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0").eval()
    prompts = [tok.apply_chat_template(messages(r), tokenize=False, add_generation_prompt=True) for r in rows]
    order = sorted(range(len(rows)), key=lambda i: len(prompts[i]))  # similar lengths per batch, less padding
    results: list[tuple[str, int, int] | None] = [None] * len(rows)
    t0 = time.time()
    for start in range(0, len(order), batch):
        idx = order[start : start + batch]
        enc = tok([prompts[i] for i in idx], return_tensors="pt", padding=True, add_special_tokens=False).to("cuda:0")
        with torch.inference_mode():
            gen = model.generate(**enc, max_new_tokens=max_new, do_sample=False, pad_token_id=tok.pad_token_id)
        new = gen[:, enc["input_ids"].shape[1] :]
        for j, i in enumerate(idx):
            ids = new[j]
            n = int((ids != tok.pad_token_id).sum())
            results[i] = (tok.decode(ids, skip_special_tokens=True), n, int(enc["attention_mask"][j].sum()))
        peak = torch.cuda.max_memory_allocated() / 2**30
        print(f"{start + len(idx)}/{len(rows)} done, {time.time() - t0:.0f}s, peak {peak:.1f} GiB, "
              f"max new {max(r[1] for r in results if r):d}", flush=True)
    return results  # type: ignore[return-value]


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--data", required=True, type=Path)
    ap.add_argument("--out", required=True, type=Path)
    ap.add_argument("--engine", choices=["vllm", "hf"], default="vllm")
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--dedupe-last", action="store_true")
    ap.add_argument("--last-n", type=int, default=None)
    ap.add_argument("--max-new", type=int, default=4096)
    ap.add_argument("--max-len", type=int, default=32768)
    ap.add_argument("--batch", type=int, default=4)
    ap.add_argument("--history", action="store_true", help="rebuild the per-instance conversation (their setup)")
    ap.add_argument("--count-only", action="store_true", help="only compare prompt token counts with theirs")
    ap.add_argument("--messages", type=Path, default=None, help="new sender messages (senders.py) replacing the stored ones")
    ap.add_argument("--online", action="store_true", help="history from our own replies (needed for a new sender)")
    args = ap.parse_args()

    rows = load_records(args.data, args.dedupe_last, args.last_n, args.history and not args.online)
    if args.messages:
        apply_messages(rows, args.messages)
    if args.limit:
        rows = rows[: args.limit]
    print(f"{len(rows)} records from {args.data}", flush=True)
    if args.count_only:  # tokenizer only, no model: does the rebuilt prompt match their stored prompt length?
        from transformers import AutoTokenizer

        tok = AutoTokenizer.from_pretrained(MODEL)
        def n_prompt(r):
            text = tok.apply_chat_template(messages(r), tokenize=False, add_generation_prompt=True)
            return len(tok(text, add_special_tokens=False)["input_ids"])

        diffs = [n_prompt(r) - r["receiver_input_tokens"] for r in rows]
        print(json.dumps({"data": str(args.data), "history": args.history, "n": len(diffs),
                          "exact": sum(d == 0 for d in diffs), "mean_diff": round(sum(diffs) / len(diffs), 1),
                          "min": min(diffs), "max": max(diffs)}), flush=True)
        return
    if args.online:
        gens = generate_hf_online(rows, args.max_new)
    elif args.engine == "vllm":
        gens = generate_vllm(rows, args.max_new, args.max_len)
    else:
        gens = generate_hf(rows, args.max_new, args.batch)

    args.out.parent.mkdir(parents=True, exist_ok=True)
    totals = defaultdict(float)
    with args.out.open("w", encoding="utf-8") as fh:
        for row, (text, ntok, nprompt) in zip(rows, gens):
            ours = score(text, row["receiver_input"], row["action_type_gold"], row["artifact_gold"])
            rec = {"instance_id": row["instance_id"], "step_t": row["step_t"], "seed": row.get("seed"),
                   "gold": [row["action_type_gold"], row["artifact_gold"]], "output": text, "output_tokens": ntok,
                   "prompt_tokens": nprompt, "their_prompt_tokens": row["receiver_input_tokens"],
                   **ours, "theirs": {k: row[k] for k in ("action_type_pred", "artifact_pred", "hit_action",
                                                           "hit_artifact", "hit_joint")}}
            fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
            totals["n"] += 1
            totals["ours_hj"] += ours["hit_joint"]
            totals["theirs_hj"] += bool(row["hit_joint"])
            totals["agree"] += ours["hit_joint"] == bool(row["hit_joint"])
            totals["same_pred"] += (ours["action_type_pred"], ours["artifact_pred"]) == (row["action_type_pred"], row["artifact_pred"])
            totals["truncated"] += ntok >= args.max_new
            totals["prompt_exact"] += nprompt == row["receiver_input_tokens"]
            totals["prompt_absdiff"] += abs(nprompt - row["receiver_input_tokens"])
    n = totals["n"]
    summary = {"data": str(args.data), "n": int(n), "ours_hit_joint": round(totals["ours_hj"] / n, 4),
               "theirs_hit_joint": round(totals["theirs_hj"] / n, 4), "hit_agreement": round(totals["agree"] / n, 4),
               "same_prediction": round(totals["same_pred"] / n, 4), "truncated": int(totals["truncated"]), "history": "online" if args.online else args.history,
               "messages": str(args.messages or ""), "prompt_tokens_exact": round(totals["prompt_exact"] / n, 4),
               "prompt_tokens_mean_absdiff": round(totals["prompt_absdiff"] / n, 1),
               "engine": args.engine, "model": MODEL}
    print(json.dumps(summary), flush=True)
    with args.out.with_suffix(".summary.json").open("w", encoding="utf-8") as fh:
        json.dump(summary, fh, indent=1)


if __name__ == "__main__":
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")
    main()
