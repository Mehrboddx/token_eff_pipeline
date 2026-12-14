"""AMA-Bench with a small local model in every role: Qwen/Qwen3.5-9B (the receiver of Xie et al.) on one GPU
is the sender, the receiver or reader, and the judge. No API calls. The question: when the model that has to
use the trajectory is small, does a CPC excerpt beat the trajectory itself (cut to a 32k window), BM25,
plain truncation and random lines?

Inputs (what the sender or reader sees):
    full       the trajectory, cut to --window Qwen tokens (first 70% + last 30%, as the reference truncation)
    act_cpc    the saved 4k context: action log + CPC-selected observation lines (contexts.jsonl)
    act_random the same layout with random observation lines (contexts.jsonl)
    bm25       the saved 4k reference BM25 context (contexts.jsonl)
    trunc      the trajectory cut to 4,000 cl100k tokens, as the saved contexts are budgeted

Conditions:
    l_ro             the receiver alone (task and question)
    l_s_<input>      a sender reads <input> and writes a message of at most 128 cl100k tokens; the receiver
                     answers from the task, the question and the message (prompts of handoff.py)
    l_s_full_batch   the sender reads `full` once per episode and writes a message for each question
    l_r_<input>      the model reads <input> and answers directly (prompts of answer.py)

Stages: answer (senders, then receivers and readers), judge (the reference judge prompt), agree (the local judge
on answers the Gemini judge already scored, to report how often they agree).

    python -m integrations.amabench.local answer --episodes logs_ama/episodes.jsonl --contexts logs_ama/contexts.jsonl \
        --exclude logs_ama/pilot_episodes.jsonl --per-domain 4 --seed 3 --out-dir logs_ama/local
"""

import argparse
import json
import random
import time
from pathlib import Path

from integrations.amabench.answer import HEADER, PARTIAL_NOTE, SINGLE, parse_answers
from integrations.amabench.contexts import step_block, truncate
from integrations.amabench.data import count_tokens, sample
from integrations.amabench.handoff import MESSAGE, PARTIAL, RECEIVER, SENDER, batch_sender_prompt, cut
from integrations.amabench.judge import judge_prompt, verdict

MODEL = "Qwen/Qwen3.5-9B"
READER = "local/qwen3.5-9b"
SAVED = ("act_cpc", "act_random", "bm25")
INPUTS = ("full", "act_cpc", "act_random", "bm25", "trunc")
CONDITIONS = (["l_ro", "l_s_full_batch"] + [f"l_s_{name}" for name in INPUTS] + [f"l_r_{name}" for name in INPUTS])


class Model:
    def __init__(self):
        import torch
        from transformers import AutoModelForCausalLM, AutoTokenizer

        self.torch = torch
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModelForCausalLM.from_pretrained(MODEL, dtype=torch.bfloat16, device_map="cuda:0").eval()

    def window(self, text: str, budget: int) -> str:
        """First 70% and last 30% of `budget` Qwen tokens, as the reference truncation."""
        ids = self.tok(text, add_special_tokens=False)["input_ids"]
        if len(ids) <= budget:
            return text
        head = int(budget * 0.7)
        return (self.tok.decode(ids[:head]) + "\n[... middle of the trajectory cut ...]\n"
                + self.tok.decode(ids[len(ids) - (budget - head):]))

    def __call__(self, prompt: str, max_new: int, thinking: bool = False) -> dict:
        text = self.tok.apply_chat_template([{"role": "user", "content": prompt}], tokenize=False,
                                            add_generation_prompt=True, enable_thinking=thinking)
        enc = self.tok(text, return_tensors="pt", add_special_tokens=False).to("cuda:0")
        try:
            with self.torch.inference_mode():
                gen = self.model.generate(**enc, max_new_tokens=max_new, do_sample=False,
                                          pad_token_id=self.tok.eos_token_id)
        except self.torch.cuda.OutOfMemoryError as caught:
            self.torch.cuda.empty_cache()
            return {"text": "", "prompt_tokens": enc["input_ids"].shape[1], "completion_tokens": 0,
                    "error": f"OutOfMemoryError: {caught}"[:300]}
        ids = gen[0, enc["input_ids"].shape[1]:]
        reply = self.tok.decode(ids, skip_special_tokens=True)
        if "</think>" in reply:
            reply = reply.split("</think>", 1)[1]
        return {"text": reply.strip(), "prompt_tokens": enc["input_ids"].shape[1], "completion_tokens": len(ids),
                "error": ""}


def load_jsonl(path: Path) -> list[dict]:
    return [json.loads(line) for line in path.open(encoding="utf-8")] if path.exists() else []


def append(path: Path, row: dict) -> None:
    with path.open("a", encoding="utf-8") as sink:
        sink.write(json.dumps(row, ensure_ascii=False) + "\n")


def choose_episodes(args) -> list[dict]:
    episodes = load_jsonl(Path(args.episodes))
    if args.exclude:
        drop = {e["episode_id"] for e in load_jsonl(Path(args.exclude))}
        episodes = [e for e in episodes if e["episode_id"] not in drop]
    if args.per_domain:
        episodes = sample(episodes, args.per_domain, args.seed)
    return episodes[:args.max_episodes] if args.max_episodes else episodes


def answer(args, model: Model) -> None:
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    episodes = choose_episodes(args)
    wanted = {qa["question_uuid"] for e in episodes for qa in e["qa_pairs"]}
    conditions = args.conditions.split(",")
    saved = {}
    with Path(args.contexts).open(encoding="utf-8") as source:
        for line in source:
            row = json.loads(line)
            if row["question_uuid"] in wanted and row["condition"] in SAVED and not row["error"]:
                saved[(row["question_uuid"], row["condition"])] = row["text"]
    messages_path, answers_path = out_dir / "messages.jsonl", out_dir / "answers.jsonl"
    messages = {(r["question_uuid"], r["condition"]): r for r in load_jsonl(messages_path) if not r["error"]}
    done = {(r["question_uuid"], r["condition"]) for r in load_jsonl(answers_path) if not r["error"]}
    print(f"{len(episodes)} episodes, {len(wanted)} questions, conditions {conditions}", flush=True)
    t0, calls = time.time(), 0

    def inputs(episode: dict, qa: dict, name: str) -> str | None:
        if name == "full":
            return model.window("\n".join(step_block(s) for s in episode["trajectory"]), args.window)
        if name == "trunc":
            return truncate("\n".join(step_block(s) for s in episode["trajectory"]), args.budget)
        return saved.get((qa["question_uuid"], name))

    def tick():
        nonlocal calls
        calls += 1
        if calls % 50 == 0:
            peak = model.torch.cuda.max_memory_allocated() / 2**30
            print(f"{calls} calls, {time.time() - t0:.0f}s, peak {peak:.1f} GiB", flush=True)

    for episode in episodes:
        cache = {}
        for condition in conditions:
            # senders first: the message of each question (one call per episode for the batch sender)
            if condition == "l_s_full_batch" and any((qa["question_uuid"], condition) not in messages
                                                     for qa in episode["qa_pairs"]):
                cache.setdefault("full", inputs(episode, None, "full"))
                result = model(batch_sender_prompt(episode, cache["full"], args.message_budget),
                               len(episode["qa_pairs"]) * 4 * args.message_budget)
                tick()
                texts = parse_answers(result["text"].replace("Message[", "Answer["), len(episode["qa_pairs"]))
                for qa, text in zip(episode["qa_pairs"], texts):
                    message, was_cut = cut(text, args.message_budget)
                    row = {"question_uuid": qa["question_uuid"], "condition": condition, "message": message,
                           "cut": was_cut, "prompt_tokens": result["prompt_tokens"] / len(texts),
                           "error": result["error"] or ("" if message else "no message for this question")}
                    append(messages_path, row)
                    if not row["error"]:
                        messages[(qa["question_uuid"], condition)] = row
            elif condition.startswith("l_s_") and condition != "l_s_full_batch":
                name = condition[len("l_s_"):]
                for qa in episode["qa_pairs"]:
                    if (qa["question_uuid"], condition) in messages:
                        continue
                    context = cache.setdefault(name, None) if name == "full" else None
                    context = context or inputs(episode, qa, name)
                    if name == "full":
                        cache["full"] = context
                    if context is None:
                        continue
                    prompt = SENDER.format(budget=args.message_budget, task=episode["task"], context=context,
                                           question=qa["question"], note="" if name == "full" else PARTIAL)
                    result = model(prompt, 4 * args.message_budget)
                    tick()
                    message, was_cut = cut(result["text"], args.message_budget)
                    row = {"question_uuid": qa["question_uuid"], "condition": condition, "message": message,
                           "cut": was_cut, "prompt_tokens": result["prompt_tokens"], "error": result["error"]}
                    append(messages_path, row)
                    if not row["error"]:
                        messages[(qa["question_uuid"], condition)] = row
            # then the receiver or reader answers each question
            for qa in episode["qa_pairs"]:
                key = (qa["question_uuid"], condition)
                if key in done:
                    continue
                if condition == "l_ro" or condition.startswith("l_s_"):
                    if condition == "l_ro":
                        block = ""
                    elif key in messages:
                        block = MESSAGE.format(message=messages[key]["message"])
                    else:
                        continue
                    prompt = RECEIVER.format(task=episode["task"], message=block, question=qa["question"])
                else:
                    name = condition[len("l_r_"):]
                    context = cache["full"] if name == "full" and "full" in cache else inputs(episode, qa, name)
                    if name == "full":
                        cache["full"] = context
                    if context is None:
                        continue
                    memory = HEADER.format(task=episode["task"], note="" if name == "full" else PARTIAL_NOTE,
                                           context=context)
                    prompt = SINGLE.format(memory=memory, question=qa["question"])
                result = model(prompt, 512)
                tick()
                row = {"episode_id": episode["episode_id"], "question_uuid": qa["question_uuid"],
                       "condition": condition, "reader": READER, "answer": parse_answers(result["text"], 1)[0],
                       "raw": result["text"][:3000], "prompt_tokens": result["prompt_tokens"],
                       "completion_tokens": result["completion_tokens"], "error": result["error"]}
                append(answers_path, row)
                if not row["error"]:
                    done.add(key)
    print(f"answer stage done: {calls} calls, {time.time() - t0:.0f}s", flush=True)


def judge_rows(model: Model, episodes: dict, rows: list[dict], out: Path, judge_name: str) -> None:
    questions = {qa["question_uuid"]: (e, qa) for e in episodes.values() for qa in e["qa_pairs"]}
    done = {(r["question_uuid"], r["condition"], r["reader"]) for r in load_jsonl(out) if not r["error"]}
    for count, row in enumerate(rows, 1):
        key = (row["question_uuid"], row["condition"], row["reader"])
        if key in done or row["question_uuid"] not in questions:
            continue
        episode, qa = questions[row["question_uuid"]]
        record = {k: row[k] for k in ("episode_id", "question_uuid", "condition", "reader")}
        if not row["answer"].strip():
            record.update(score=0.0, parsed=True, judge=judge_name, raw="", error="")
        else:
            result = model(judge_prompt(episode, qa, row["answer"]), 16)
            score = verdict(result["text"])
            record.update(score=score or 0.0, parsed=score is not None, judge=judge_name, raw=result["text"][:200],
                          error=result["error"])
        append(out, record)
        if count % 200 == 0:
            print(f"judged {count}/{len(rows)}", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("stage", choices=["answer", "judge", "agree", "all"])
    parser.add_argument("--episodes", default="logs_ama/episodes.jsonl")
    parser.add_argument("--contexts", default="logs_ama/contexts.jsonl")
    parser.add_argument("--exclude", help="a jsonl of episodes to leave out (the pilot)")
    parser.add_argument("--per-domain", type=int, default=4)
    parser.add_argument("--seed", type=int, default=3)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--window", type=int, default=32_000, help="Qwen tokens of trajectory for `full`")
    parser.add_argument("--budget", type=int, default=4000, help="cl100k tokens for `trunc` (as the saved contexts)")
    parser.add_argument("--message-budget", type=int, default=128)
    parser.add_argument("--out-dir", default="logs_ama/local")
    parser.add_argument("--gemini-judged", default="logs_ama/judged.jsonl", help="for the agree stage")
    parser.add_argument("--gemini-answers", default="logs_ama/answers.jsonl", help="for the agree stage")
    parser.add_argument("--agree-sample", type=int, default=400)
    args = parser.parse_args()

    model = Model()
    out_dir = Path(args.out_dir)
    if args.stage in ("answer", "all"):
        answer(args, model)
    if args.stage in ("judge", "all"):
        episodes = {e["episode_id"]: e for e in load_jsonl(Path(args.episodes))}
        rows = [r for r in load_jsonl(out_dir / "answers.jsonl") if not r["error"]]
        judge_rows(model, episodes, rows, out_dir / "judged.jsonl", READER)
    if args.stage in ("agree", "all"):
        # the local judge on answers the Gemini judge scored (held-out episodes of the earlier full run)
        episodes = {e["episode_id"]: e for e in load_jsonl(Path(args.episodes))}
        if args.exclude:
            for e in load_jsonl(Path(args.exclude)):
                episodes.pop(e["episode_id"], None)
        gemini = {(r["question_uuid"], r["condition"], r["reader"]): r for r in load_jsonl(Path(args.gemini_judged))
                  if not r["error"] and r["parsed"]}
        answers = [r for r in load_jsonl(Path(args.gemini_answers))
                   if not r["error"] and r["episode_id"] in episodes
                   and (r["question_uuid"], r["condition"], r["reader"]) in gemini]
        answers = random.Random(0).sample(answers, min(args.agree_sample, len(answers)))
        out = out_dir / "agree.jsonl"
        judge_rows(model, episodes, answers, out, READER)
        local = {(r["question_uuid"], r["condition"], r["reader"]): r["score"] for r in load_jsonl(out) if not r["error"]}
        pairs = [(gemini[k]["score"], s) for k, s in local.items() if k in gemini]
        agree = sum(a == b for a, b in pairs) / max(1, len(pairs))
        print(f"agree: {len(pairs)} answers, local judge = Gemini judge on {agree:.3f}; "
              f"yes rate Gemini {sum(a for a, _ in pairs) / max(1, len(pairs)):.3f}, "
              f"local {sum(b for _, b in pairs) / max(1, len(pairs)):.3f}", flush=True)


if __name__ == "__main__":
    main()
