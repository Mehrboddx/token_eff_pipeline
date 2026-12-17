"""The replay actor through an API model (LiteLLM): answers the prompts that `act --prompts-out` rendered, so the
instructions, memory and event are byte-for-byte the ones the local actor read. Writes records in act.py's form
(score.py reads them unchanged) and stops before the spend passes --cap dollars. Resumes: prompts already
answered without error in --out are skipped.

    python -m integrations.replay.act --fixtures F --contexts C --out /nonexistent --tool target \
        --sizes 64000 --arms bm25,provence,full --ignore-fits --sample 10 --prompts-out logs_replay/api/prompts.jsonl
    python -m integrations.replay.act_api --prompts logs_replay/api/prompts.jsonl --out logs_replay/api/actions.jsonl
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from integrations.hscbench.llm import complete
from integrations.replay.act import parse

KEY = ("pair_id", "size", "side", "arm")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="vertex_ai/gemini-3.5-flash-lite")
    parser.add_argument("--reasoning", default="minimal", help="reasoning effort ('' for the model default)")
    parser.add_argument("--max-new", type=int, default=1024)
    parser.add_argument("--price-in", type=float, default=0.30, help="$ per million input tokens")
    parser.add_argument("--price-out", type=float, default=2.50, help="$ per million output tokens")
    parser.add_argument("--cap", type=float, default=3.0, help="stop before the spend in --out passes this ($)")
    parser.add_argument("--workers", type=int, default=6)
    args = parser.parse_args()

    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done, spent = set(), 0.0
    if out.exists():
        for r in map(json.loads, out.open(encoding="utf-8")):
            spent += r.get("cost", 0.0)
            if not r["error"]:
                done.add(tuple(r[k] for k in KEY))
    prompts = [p for p in map(json.loads, Path(args.prompts).open(encoding="utf-8"))
               if tuple(p[k] for k in KEY) not in done]
    # the largest prompt bounds what one more call can cost; stop before the cap, not after it
    worst = max((p["prompt_cl100k"] for p in prompts), default=0) * 1.15 / 1e6 * args.price_in \
        + args.max_new / 1e6 * args.price_out
    print(f"{len(prompts)} prompts to answer, ${spent:.2f} spent so far, cap ${args.cap:.2f}", flush=True)

    lock = threading.Lock()
    state = {"spent": spent, "count": 0, "stopped": False}

    def answer(p: dict) -> None:
        with lock:
            if state["stopped"] or state["spent"] + args.workers * worst > args.cap:
                state["stopped"] = True
                return
        result = complete(args.model, [{"role": "user", "content": p["prompt"]}], max_tokens=args.max_new,
                          reasoning_effort=args.reasoning or None, temperature=0.0)
        actions, parse_error = parse(result["text"])
        cost = result["prompt_tokens"] / 1e6 * args.price_in + result["completion_tokens"] / 1e6 * args.price_out
        record = {**{k: p[k] for k in KEY}, "tool": p["tool"], "model": args.model, "actions": actions,
                  "parse_error": parse_error, "raw": result["text"][:2000], "prompt_tokens": result["prompt_tokens"],
                  "completion_tokens": result["completion_tokens"], "prompt_cl100k": p["prompt_cl100k"],
                  "memory_cl100k": p["memory_cl100k"], "cost": cost, "error": result["error"]}
        with lock:
            state["spent"] += cost
            state["count"] += 1
            with out.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            if state["count"] % 25 == 0 or record["error"]:
                print(f"{state['count']}/{len(prompts)} ${state['spent']:.2f} {record['error'] or ''}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(answer, prompts))
    print(f"act_api done: {state['count']} answered, ${state['spent']:.2f} spent"
          + (" (stopped at the cap)" if state["stopped"] else ""), flush=True)


if __name__ == "__main__":
    main()
