"""The fixed reader answers each question from each arm's memory, and the official functions score the answers.

Reader: Qwen/Qwen3.5-9B, the paper's reader, on one GPU through transformers, with the official domain system
prompt and message layout (text only). Departures from the paper's runs, the same for every arm: greedy
decoding instead of temperature 0.6 (paired comparisons without sampling noise), thinking off, at most
--max-new tokens (2048: at 768 about a quarter of the smoke replies were cut before their \\boxed answer).
Scoring: evaluation/qa_eval_metrics.py of the pinned official clone; an answer of "unknown" counts as wrong, as
in the harness. The two LLM-judged types (abstention and gotchas, judged by GPT-5.2 in the paper) are answered and
stored but not scored here (judged=False); questions with a screenshot are left out.

    python -m integrations.lmev2.read --contexts logs_lmev2/contexts.jsonl --out logs_lmev2/answers.jsonl

Rows of the budget sweep (budget_sweep.py, several budgets per arm): --budgets 16000,32000 keeps those budgets,
and each answer's arm is named arm/16k (score.py then pairs arms at the same budget).

    python -m integrations.lmev2.read --contexts logs_lmev2/budget/kept4b.jsonl --budgets 16000 --arms bm25,cpcq@4b

Rows that carry their memory text ("memory", e.g. arbr.py's AgentRunbook-R contexts) are read as given.

An API reader (read_api.py) answers the same prompts: --prompts-out writes each row's system prompt and user
message instead of reading (no model), and --rescore applies the official scoring to the API's raw replies.

    python -m integrations.lmev2.read --contexts logs_lmev2/budget/kept4b.jsonl --budgets 16000 \
        --arms bm25,cpcq@4b --prompts-out logs_rep/lmev2/prompts.jsonl
    python -m integrations.lmev2.read --rescore logs_rep/lmev2/raw_r1.jsonl --out logs_rep/lmev2/answers_r1.jsonl
"""

import argparse
import json
import time
from pathlib import Path

from integrations.lmev2.data import (
    LLM_JUDGED,
    count_tokens,
    load_questions,
    load_units,
    metrics,
    render,
    system_prompts,
    user_message,
)

MODEL = "Qwen/Qwen3.5-9B"


class Reader:
    def __init__(self):
        from integrations.amabench.local import Model

        self.base = Model()
        self.torch = self.base.torch

    def __call__(self, system: str, user: str, max_new: int) -> dict:
        tok, torch = self.base.tok, self.torch
        text = tok.apply_chat_template([{"role": "system", "content": system}, {"role": "user", "content": user}],
                                       tokenize=False, add_generation_prompt=True, enable_thinking=False)
        enc = tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        try:
            with torch.inference_mode():
                gen = self.base.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                               pad_token_id=tok.eos_token_id)
        except torch.cuda.OutOfMemoryError as caught:
            torch.cuda.empty_cache()
            return {"text": "", "prompt_tokens": enc["input_ids"].shape[1], "completion_tokens": 0,
                    "error": f"OutOfMemoryError: {caught}"[:300]}
        ids = gen[0, enc["input_ids"].shape[1]:]
        reply = tok.decode(ids, skip_special_tokens=True)
        if "</think>" in reply:
            reply = reply.split("</think>", 1)[1]
        return {"text": reply.strip(), "prompt_tokens": enc["input_ids"].shape[1], "completion_tokens": len(ids),
                "error": ""}


def score(qa, question: dict, reply: str) -> dict:
    """The harness's score_prediction for deterministic eval functions."""
    parsed = qa.extract_boxed_answer(reply)
    name = qa.eval_name(question["eval_function"])
    if name in LLM_JUDGED:
        return {"parsed": parsed, "eval": name, "judged": False, "correct": None}
    unknown = qa.is_unknown(parsed)
    correct = False if unknown else qa.score_to_bool(qa.eval_from_spec(question["eval_function"], parsed,
                                                                       question["answer"]))
    return {"parsed": parsed, "eval": name, "judged": True, "correct": bool(correct), "unknown": unknown}


def write_prompts(rows: list[dict], questions: dict, prompts: dict, units_dir: Path, tier: str, path: Path) -> None:
    """The reader's exact system prompt and user message for each row, for an API reader."""
    path.parent.mkdir(parents=True, exist_ok=True)
    count = 0
    with path.open("w", encoding="utf-8") as sink:
        for domain in ("web", "enterprise"):
            todo = [r for r in rows if r["domain"] == domain]
            if not todo:
                continue
            units, metas = (None, None) if all("memory" in r for r in todo) else load_units(units_dir, domain, tier)
            for row in todo:
                q = questions[row["question_id"]]
                memory = row["memory"] if "memory" in row else render(units, metas, row["kept"])
                user = user_message(memory, q["question"])
                sink.write(json.dumps({"question_id": q["id"], "domain": domain, "arm": row["arm"],
                                       "question_type": q["question_type"], "memory_tokens": row["tokens"],
                                       "system": prompts[domain], "user": user,
                                       "prompt_cl100k": count_tokens(prompts[domain]) + count_tokens(user)},
                                      ensure_ascii=False) + "\n")
                count += 1
    print(f"wrote {count} prompts to {path}", flush=True)


def rescore(qa, questions: dict, raw: Path, out: Path) -> None:
    """Records in this reader's form, with the official scoring, from read_api.py's raw replies (last reply per
    question and arm wins; failed calls are kept as errors, unscored)."""
    latest = {}
    for r in map(json.loads, raw.open(encoding="utf-8")):
        latest[(r["question_id"], r["arm"])] = r
    with out.open("w", encoding="utf-8") as sink:
        for r in latest.values():
            q = questions[r["question_id"]]
            record = {"question_id": q["id"], "domain": r["domain"], "arm": r["arm"], "question_type": q["question_type"],
                      "raw": r["raw"][:4000], "prompt_tokens": r["prompt_tokens"],
                      "completion_tokens": r["completion_tokens"], "memory_tokens": r["memory_tokens"],
                      "model": r["model"], "error": r["error"]}
            if not r["error"]:
                record.update(score(qa, q, r["raw"]))
            sink.write(json.dumps(record, ensure_ascii=False) + "\n")
    print(f"rescored {len(latest)} replies into {out}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--repo", default="third_party/lmev2", help="pinned clone of the official repository")
    parser.add_argument("--units", default="logs_lmev2/units")
    parser.add_argument("--tier", default="small")
    parser.add_argument("--contexts", default="logs_lmev2/contexts.jsonl")
    parser.add_argument("--out", default="logs_lmev2/answers.jsonl")
    parser.add_argument("--arms", default="")
    parser.add_argument("--budgets", default="", help="budget sweep rows: these budgets, arms named arm/16k")
    parser.add_argument("--max-new", type=int, default=2048)
    parser.add_argument("--show", type=int, default=0, help="print this many prompts and stop (no model)")
    parser.add_argument("--prompts-out", default="", help="write the prompts here (jsonl) instead of reading")
    parser.add_argument("--rescore", default="", help="score an API reader's raw replies (read_api.py) into --out")
    args = parser.parse_args()

    questions = load_questions(Path(args.data))
    prompts = system_prompts(Path(args.repo))
    qa = metrics(Path(args.repo))
    if args.rescore:
        rescore(qa, questions, Path(args.rescore), Path(args.out))
        return
    arms = set(args.arms.split(",")) if args.arms else None
    budgets = {int(b) for b in args.budgets.split(",")} if args.budgets else None
    rows = [r for r in map(json.loads, Path(args.contexts).open(encoding="utf-8"))
            if not r["error"] and (arms is None or r["arm"] in arms) and (budgets is None or r["budget"] in budgets)]
    if budgets is not None:
        rows = [{**r, "arm": f"{r['arm']}/{r['budget'] // 1000}k"} for r in rows]
    if args.prompts_out:
        write_prompts(rows, questions, prompts, Path(args.units), args.tier, Path(args.prompts_out))
        return
    out = Path(args.out)
    done = set()
    if out.exists():
        done = {(r["question_id"], r["arm"]) for r in map(json.loads, out.open(encoding="utf-8")) if not r["error"]}
    rows = [r for r in rows if (r["question_id"], r["arm"]) not in done]
    print(f"{len(rows)} answers to write", flush=True)
    reader = None if args.show else Reader()
    t0, count = time.time(), 0
    for domain in ("web", "enterprise"):
        todo = [r for r in rows if r["domain"] == domain]
        if not todo:
            continue
        units, metas = (None, None) if all("memory" in r for r in todo) else load_units(Path(args.units), domain,
                                                                                         args.tier)
        for row in todo:
            q = questions[row["question_id"]]
            memory = row["memory"] if "memory" in row else render(units, metas, row["kept"])
            user = user_message(memory, q["question"])
            if args.show:
                print("=" * 100, "\n", row["question_id"], row["arm"], q["answer"], "\n", prompts[domain][:300], "...\n",
                      user[:3000], "\n...", user[-600:])
                count += 1
                if count >= args.show:
                    return
                continue
            result = reader(prompts[domain], user, args.max_new)
            record = {"question_id": q["id"], "domain": domain, "arm": row["arm"], "question_type": q["question_type"],
                      "raw": result["text"][:4000], "prompt_tokens": result["prompt_tokens"],
                      "completion_tokens": result["completion_tokens"], "memory_tokens": row["tokens"],
                      "error": result["error"]}
            if not result["error"]:
                record.update(score(qa, q, result["text"]))
            with out.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(record, ensure_ascii=False) + "\n")
            count += 1
            if count % 50 == 0 or record["error"]:
                print(f"{count}/{len(rows)} {time.time() - t0:.0f}s {record['error']}", flush=True)
    print(f"read done: {count} answers, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
