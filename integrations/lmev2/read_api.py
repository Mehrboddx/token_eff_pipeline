"""The LongMemEval-V2 reader through an API model (LiteLLM): answers the prompts that `read --prompts-out` rendered,
so the system prompt, memory and question are byte-for-byte the ones the local reader read. Writes the raw replies;
`read --rescore` scores them with the official functions. Stops before the spend in --out passes --cap dollars.
Resumes: prompts already answered without error in --out are skipped.

    python -m integrations.lmev2.read_api --prompts logs_rep/lmev2/prompts.jsonl --out logs_rep/lmev2/raw_r1.jsonl
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from integrations.hscbench.llm import complete

KEY = ("question_id", "arm")


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--prompts", required=True)
    parser.add_argument("--out", required=True)
    parser.add_argument("--model", default="vertex_ai/gemini-3.5-flash-lite")
    parser.add_argument("--reasoning", default="minimal", help="reasoning effort ('' for the model default)")
    parser.add_argument("--max-new", type=int, default=2048, help="as the local reader (read.py --max-new)")
    parser.add_argument("--price-in", type=float, default=0.30, help="$ per million input tokens")
    parser.add_argument("--price-out", type=float, default=2.50, help="$ per million output tokens")
    parser.add_argument("--cap", type=float, default=5.0, help="stop before the spend in --out passes this ($)")
    parser.add_argument("--limit", type=int, default=0, help="answer only the first N prompts (smoke test)")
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
    prompts = list(map(json.loads, Path(args.prompts).open(encoding="utf-8")))
    if args.limit:
        prompts = prompts[:args.limit]
    prompts = [p for p in prompts if tuple(p[k] for k in KEY) not in done]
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
        result = complete(args.model, [{"role": "system", "content": p["system"]}, {"role": "user", "content": p["user"]}],
                          max_tokens=args.max_new, reasoning_effort=args.reasoning or None, temperature=0.0)
        cost = result["prompt_tokens"] / 1e6 * args.price_in + result["completion_tokens"] / 1e6 * args.price_out
        record = {**{k: p[k] for k in KEY}, "domain": p["domain"], "model": args.model, "raw": result["text"][:6000],
                  "prompt_tokens": result["prompt_tokens"], "completion_tokens": result["completion_tokens"],
                  "memory_tokens": p["memory_tokens"], "cost": cost, "error": result["error"]}
        with lock:
            state["spent"] += cost
            state["count"] += 1
            with out.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            if state["count"] % 50 == 0 or record["error"]:
                print(f"{state['count']}/{len(prompts)} ${state['spent']:.2f} {record['error'] or ''}", flush=True)

    with ThreadPoolExecutor(args.workers) as pool:
        list(pool.map(answer, prompts))
    print(f"read_api done: {state['count']} answered, ${state['spent']:.2f} spent"
          + (" (stopped at the cap)" if state["stopped"] else ""), flush=True)


if __name__ == "__main__":
    main()
