"""AMA-Bench as a sender -> receiver handoff, after Xie et al. (NeurIPS 2026, "Bayes-Sufficient
Compression Is Not Enough"): a sender reads the trajectory (or an excerpt of it) and writes a message
of at most B tokens; a receiver that never sees the trajectory answers the question from the task,
the question and that message.

Senders (condition names in the answers file):
    h_full        reads the whole trajectory (as the reader's `full`, cut at 700k tokens)
    h_full_batch  reads the whole trajectory once per episode and writes a message for each of its questions
    h_act_cpc     reads the saved 4k act_cpc context (action log + CPC-selected observation lines)
    h_act_random  reads the saved 4k act_random context (same layout, random observation lines)
    h_actions     reads the saved action-log context
    ro            no sender: the receiver answers from the task and question alone

The sender prompt follows theirs: the receiver sees only the message, so the message states the
answer first, then the evidence. Messages are cut to B cl100k tokens (their enforcer cuts too).
Rows go to an answers file in the format of answer.py, so judge.py and score.py read them.

    python -m integrations.amabench.handoff --episodes logs_ama/episodes.jsonl \
        --contexts logs_ama/contexts.jsonl --only logs_ama/pilot_episodes.jsonl --per-domain 1 \
        --out logs_ama/handoff_answers.jsonl
"""

import argparse
import json
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from integrations.amabench.answer import FULL_LIMIT, parse_answers
from integrations.amabench.contexts import step_block, truncate
from integrations.amabench.data import _encoding, count_tokens, sample
from integrations.hscbench.llm import complete

SENDERS = {"h_full": "full", "h_full_batch": "full", "h_act_cpc": "act_cpc", "h_act_random": "act_random",
           "h_actions": "actions"}

SENDER = """You are the SENDER agent in a two-agent system.
You can see the agent trajectory below. The RECEIVER agent cannot: it sees only the task description,
the question and YOUR message, and must answer the question from them.

Write a message of at most {budget} tokens that lets the receiver answer correctly.
State the answer first, as directly as you can. Then give the key evidence: step numbers and exact
values, names or states from the trajectory. No preamble.

## Task Description
{task}

## Agent Trajectory{note}
{context}

## Question
{question}

Message:"""
PARTIAL = " (only some steps and lines are shown)"

# h_full_batch: the sender reads the whole trajectory once per episode and writes one message per question,
# as the reference long-context method answers all of an episode's questions in one call.
SENDER_BATCH = """You are the SENDER agent in a two-agent system.
You can see the agent trajectory below. The RECEIVER agent cannot: for each question it sees only the task
description, that question and YOUR message for it, and must answer from them.

For each question, write a separate message of at most {budget} tokens that lets the receiver answer correctly.
State the answer first, as directly as you can. Then give the key evidence: step numbers and exact
values, names or states from the trajectory. No preamble.

## Task Description
{task}

## Agent Trajectory
{context}

## Questions
{questions}
## Format
{slots}"""

RECEIVER = """## Task Description
{task}

## Agent Trajectory
The trajectory is not available to you.{message}

## Questions
Question 1: {question}

## Instructions
Provide a direct and concise answer.

Answer[1]: [your answer here]"""
MESSAGE = "\n\n## Message from the sender (an agent that has read the trajectory)\n{message}"


def cut(text: str, budget: int) -> tuple[str, bool]:
    ids = _encoding().encode(text or "", disallowed_special=())
    return (text.strip(), False) if len(ids) <= budget else (_encoding().decode(ids[:budget]).strip(), True)


def batch_sender_prompt(episode: dict, context: str, budget: int) -> str:
    questions = "\n".join(f"Question {i}: {qa['question']}\n" for i, qa in enumerate(episode["qa_pairs"], 1))
    slots = "\n".join(f"Message[{i}]: [message for question {i}]" for i in range(1, len(episode["qa_pairs"]) + 1))
    return SENDER_BATCH.format(budget=budget, task=episode["task"], context=context, questions=questions, slots=slots)


def sender_context(episode: dict, condition: str, contexts: dict, question_uuid: str) -> str | None:
    if condition in ("h_full", "h_full_batch"):
        return truncate("\n".join(step_block(step) for step in episode["trajectory"]), FULL_LIMIT)
    row = contexts.get((question_uuid, SENDERS[condition]))
    return row["text"] if row else None


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", default="logs_ama/episodes.jsonl")
    parser.add_argument("--contexts", default="logs_ama/contexts.jsonl")
    parser.add_argument("--only", help="a jsonl of episodes to draw from (e.g. the pilot episodes)")
    parser.add_argument("--exclude", help="a jsonl of episodes to leave out (e.g. the pilot, for held-out runs)")
    parser.add_argument("--per-domain", type=int, default=0, help="episodes per domain (0: all)")
    parser.add_argument("--max-episodes", type=int, default=0, help="at most this many episodes (0: all)")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", default="logs_ama/handoff_answers.jsonl")
    parser.add_argument("--messages", default=None, help="sender messages (default: <out> with _messages)")
    parser.add_argument("--conditions", default="ro," + ",".join(SENDERS))
    parser.add_argument("--budget", type=int, default=128, help="message budget B (cl100k tokens)")
    parser.add_argument("--sender", default="vertex_ai/gemini-3.5-flash-lite")
    parser.add_argument("--receiver", default="vertex_ai/gemini-3.5-flash-lite")
    parser.add_argument("--reasoning", default="minimal")
    parser.add_argument("--workers", type=int, default=8)
    args = parser.parse_args()

    episodes = [json.loads(line) for line in Path(args.episodes).open(encoding="utf-8")]
    if args.only:
        keep = {json.loads(line)["episode_id"] for line in Path(args.only).open(encoding="utf-8")}
        episodes = [e for e in episodes if e["episode_id"] in keep]
    if args.exclude:
        drop = {json.loads(line)["episode_id"] for line in Path(args.exclude).open(encoding="utf-8")}
        episodes = [e for e in episodes if e["episode_id"] not in drop]
    if args.per_domain:
        episodes = sample(episodes, args.per_domain, args.seed)
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]
    wanted = {qa["question_uuid"] for e in episodes for qa in e["qa_pairs"]}
    conditions = args.conditions.split(",")
    contexts = {}
    if Path(args.contexts).exists():
        needed = {SENDERS[c] for c in conditions if c in SENDERS and c != "h_full"}
        with Path(args.contexts).open(encoding="utf-8") as source:
            for line in source:
                row = json.loads(line)
                if row["question_uuid"] in wanted and row["condition"] in needed and not row["error"]:
                    contexts[(row["question_uuid"], row["condition"])] = row

    out = Path(args.out)
    messages_path = Path(args.messages or str(out).replace(".jsonl", "_messages.jsonl"))
    done = set()
    if out.exists():
        done = {(r["question_uuid"], r["condition"], r["reader"]) for r in map(json.loads, out.open(encoding="utf-8"))
                if not r["error"]}
    jobs = [(e, qa, c) for e in episodes for qa in e["qa_pairs"] for c in conditions
            if (qa["question_uuid"], c, args.receiver) not in done]
    print(f"{len(episodes)} episodes, {len(wanted)} questions, {len(jobs)} jobs, B = {args.budget}", flush=True)
    lock = threading.Lock()
    batches, batch_locks = {}, {}

    def batch_messages(episode: dict, context: str, question_uuid: str) -> dict:
        """One sender call per episode (made once, shared by its questions): this question's message,
        and the call's tokens split evenly over the episode's questions."""
        key = episode["episode_id"]
        with lock:
            episode_lock = batch_locks.setdefault(key, threading.Lock())
        with episode_lock:
            if key not in batches or batches[key]["error"]:
                count = len(episode["qa_pairs"])
                result = complete(args.sender, [{"role": "user", "content": batch_sender_prompt(episode, context, args.budget)}],
                                  max_tokens=count * 4 * args.budget, reasoning_effort=args.reasoning or None)
                texts = parse_answers(result["text"].replace("Message[", "Answer["), count)
                batches[key] = {**result, "messages": dict(zip((qa["question_uuid"] for qa in episode["qa_pairs"]), texts)),
                                "count": count}
            batch = batches[key]
        share = lambda field: batch[field] / batch["count"]
        error = batch["error"] or ("" if batch["messages"].get(question_uuid) else "no message for this question")
        return {"text": batch["messages"].get(question_uuid, ""), "error": error, "prompt_tokens": share("prompt_tokens"),
                "cached_tokens": share("cached_tokens"), "completion_tokens": share("completion_tokens")}

    def run(job):
        episode, qa, condition = job
        row = {"episode_id": episode["episode_id"], "question_uuid": qa["question_uuid"], "condition": condition,
               "reader": args.receiver, "answer": "", "raw": "", "prompt_tokens": 0, "completion_tokens": 0,
               "sender_prompt_tokens": 0, "sender_cached_tokens": 0, "sender_completion_tokens": 0,
               "message_tokens": 0, "error": ""}
        block = ""
        if condition != "ro":
            context = sender_context(episode, condition, contexts, qa["question_uuid"])
            if context is None:
                row["error"] = f"no saved {SENDERS[condition]} context"
                return row
            if condition == "h_full_batch":
                sent = batch_messages(episode, context, qa["question_uuid"])
            else:
                prompt = SENDER.format(budget=args.budget, task=episode["task"], context=context,
                                       question=qa["question"], note="" if condition == "h_full" else PARTIAL)
                sent = complete(args.sender, [{"role": "user", "content": prompt}], max_tokens=4 * args.budget,
                                reasoning_effort=args.reasoning or None)
            if sent["error"]:
                row["error"] = "sender: " + sent["error"]
                return row
            message, was_cut = cut(sent["text"], args.budget)
            row.update(sender_prompt_tokens=sent["prompt_tokens"], sender_cached_tokens=sent["cached_tokens"],
                       sender_completion_tokens=sent["completion_tokens"], message_tokens=count_tokens(message))
            with lock, messages_path.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps({"question_uuid": qa["question_uuid"], "condition": condition,
                                       "sender": args.sender, "budget": args.budget, "message": message,
                                       "cut": was_cut, "prompt_tokens": sent["prompt_tokens"],
                                       "cached_tokens": sent["cached_tokens"],
                                       "completion_tokens": sent["completion_tokens"]}, ensure_ascii=False) + "\n")
            block = MESSAGE.format(message=message)
        prompt = RECEIVER.format(task=episode["task"], message=block, question=qa["question"])
        result = complete(args.receiver, [{"role": "user", "content": prompt}], max_tokens=1024,
                          reasoning_effort=args.reasoning or None)
        row.update(answer=parse_answers(result["text"], 1)[0], raw=result["text"][:6000],
                   prompt_tokens=result["prompt_tokens"], completion_tokens=result["completion_tokens"],
                   error="receiver: " + result["error"] if result["error"] else "")
        return row

    def write(row):
        with lock, out.open("a", encoding="utf-8") as sink:
            sink.write(json.dumps(row, ensure_ascii=False) + "\n")

    # The sender prompt puts the trajectory before the question, so an episode's questions share a long prefix.
    # The first question of each (episode, sender) runs alone first, so the provider's prefix cache is warm for
    # the others (Gemini caches repeated prefixes implicitly and bills them at a discount).
    seen, first, rest = set(), [], []
    for job in jobs:
        group = (job[0]["episode_id"], job[2])
        (rest if group in seen else first).append(job)
        seen.add(group)
    count = 0
    with ThreadPoolExecutor(args.workers) as pool:
        for phase in (first, rest):
            for row in pool.map(run, phase):
                count += 1
                write(row)
                if count % 25 == 0 or row["error"]:
                    print(f"[{count}/{len(jobs)}] {row['condition']} "
                          f"{'ERROR ' + row['error'] if row['error'] else 'ok'}", flush=True)


if __name__ == "__main__":
    main()
