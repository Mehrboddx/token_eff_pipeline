"""AMA-Bench with the trajectory behind a search tool: the receiver never sees the trajectory, but may search it
up to K times with queries of its own; each search returns about B tokens of the trajectory, and then it answers.
The search backend is the variable (after Semantic Context Handoff, arXiv 2611.24357: evidence on demand rather
than a summary handed over):

    ev_cpc     the compressor service (CPC + Provence fusion), query = the receiver's search
    ev_bm25    the reference BM25 over whole steps, query = the receiver's search
    ev_random  the compressor service with a random ranking (a new seed for each search)
    q_cpc      no searches: one CPC selection with the question as the query, K * B tokens, then the answer
               (the static selection of the earlier runs, in this prompt)

Rows go to an answers file in the format of answer.py, so judge.py and score.py read them.

    python -m integrations.amabench.evidence --episodes logs_ama/episodes.jsonl --exclude logs_ama/pilot_episodes.jsonl \
        --per-domain 2 --out logs_ama/evidence_answers.jsonl --url http://127.0.0.1:8765
"""

import argparse
import json
import re
import threading
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from integrations.amabench.contexts import bm25_context, service_context
from integrations.amabench.data import count_tokens, sample
from integrations.hscbench.llm import complete

CONDITIONS = ("ev_cpc", "ev_bm25", "ev_random", "q_cpc")

AGENT = """## Task Description
{task}

## Agent Trajectory
You cannot see the agent trajectory, but you can search it. Each search returns the parts of the trajectory
that best match your query (about {budget} tokens), each under its step number.{evidence}

## Question
{question}

## Instructions
{instructions}"""
CAN_SEARCH = """You have {left} search(es) left. Reply with exactly one line, either
SEARCH: <what to look for in the trajectory>
or, when you can answer,
ANSWER: <a direct and concise answer>"""
MUST_ANSWER = """You have no searches left. Reply with exactly one line:
ANSWER: <a direct and concise answer>"""
RESULTS = "\n\n## Search results\n{blocks}"
STATIC = "\n\n## Search results\n### Search: (the question)\n{text}"


def parse_reply(text: str) -> tuple[str, str]:
    """('search', query) or ('answer', answer); a reply with neither marker is the answer."""
    text = re.sub(r"<think>.*?</think>", "", text or "", flags=re.S).strip()
    marks = list(re.finditer(r"^\s*\**\s*(SEARCH|ANSWER)\s*\**\s*:\s*(.*)$", text, flags=re.M | re.I))
    if not marks:
        return "answer", text
    kind, rest = marks[0].group(1).lower(), marks[0].group(2)
    if kind == "answer":
        rest = text[marks[0].start(2):]  # a multi-line answer is kept whole
    return kind, rest.strip().lstrip("*").strip()


def search(episode: dict, query: str, condition: str, budget: int, url: str, call: int) -> str:
    trajectory = episode["trajectory"]
    if condition == "ev_bm25":
        return bm25_context(trajectory, query, budget)
    extra = {"selector": "random", "seed": call} if condition == "ev_random" else {}
    return service_context(trajectory, query, budget, url, extra)["text"]


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--episodes", default="logs_ama/episodes.jsonl")
    parser.add_argument("--only", help="a jsonl of episodes to draw from (e.g. the pilot episodes)")
    parser.add_argument("--exclude", help="a jsonl of episodes to leave out (e.g. the pilot, for held-out runs)")
    parser.add_argument("--per-domain", type=int, default=0)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--max-episodes", type=int, default=0)
    parser.add_argument("--max-trajectory-tokens", type=int, default=0,
                        help="leave out longer trajectories (the service is slow on the longest ones); 0: none")
    parser.add_argument("--out", default="logs_ama/evidence_answers.jsonl")
    parser.add_argument("--conditions", default=",".join(CONDITIONS))
    parser.add_argument("--searches", type=int, default=3, help="K: searches per question")
    parser.add_argument("--budget", type=int, default=1300, help="B: tokens per search result (cl100k)")
    parser.add_argument("--reader", default="vertex_ai/gemini-3.5-flash-lite")
    parser.add_argument("--reasoning", default="minimal")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--workers", type=int, default=4)
    args = parser.parse_args()

    episodes = [json.loads(line) for line in Path(args.episodes).open(encoding="utf-8")]
    if args.only:
        keep = {json.loads(line)["episode_id"] for line in Path(args.only).open(encoding="utf-8")}
        episodes = [e for e in episodes if e["episode_id"] in keep]
    if args.exclude:
        drop = {json.loads(line)["episode_id"] for line in Path(args.exclude).open(encoding="utf-8")}
        episodes = [e for e in episodes if e["episode_id"] not in drop]
    if args.max_trajectory_tokens:
        episodes = [e for e in episodes if e["full_tokens"] <= args.max_trajectory_tokens]
    if args.per_domain:
        episodes = sample(episodes, args.per_domain, args.seed)
    if args.max_episodes:
        episodes = episodes[:args.max_episodes]

    out = Path(args.out)
    done = set()
    if out.exists():
        done = {(r["question_uuid"], r["condition"], r["reader"]) for r in map(json.loads, out.open(encoding="utf-8"))
                if not r["error"]}
    jobs = [(e, qa, c) for e in episodes for qa in e["qa_pairs"] for c in args.conditions.split(",")
            if (qa["question_uuid"], c, args.reader) not in done]
    questions = sum(len(e["qa_pairs"]) for e in episodes)
    print(f"{len(episodes)} episodes, {questions} questions, {len(jobs)} jobs, K = {args.searches}, B = {args.budget}",
          flush=True)
    lock = threading.Lock()

    def ask(episode, qa, evidence, instructions):
        prompt = AGENT.format(task=episode["task"], budget=args.budget, evidence=evidence, question=qa["question"],
                              instructions=instructions)
        return complete(args.reader, [{"role": "user", "content": prompt}], max_tokens=1024,
                        reasoning_effort=args.reasoning or None)

    def run(job):
        episode, qa, condition = job
        row = {"episode_id": episode["episode_id"], "question_uuid": qa["question_uuid"], "condition": condition,
               "reader": args.reader, "answer": "", "raw": "", "searches": [], "evidence_tokens": 0,
               "prompt_tokens": 0, "completion_tokens": 0, "calls": 0, "error": ""}
        try:
            if condition == "q_cpc":
                text = service_context(episode["trajectory"], qa["question"], args.searches * args.budget, args.url, {})["text"]
                row["evidence_tokens"] = count_tokens(text)
                result = ask(episode, qa, STATIC.format(text=text), MUST_ANSWER)
                row.update(calls=1, prompt_tokens=result["prompt_tokens"], completion_tokens=result["completion_tokens"])
                if result["error"]:
                    raise RuntimeError("reader: " + result["error"])
                row.update(answer=parse_reply(result["text"])[1], raw=result["text"][:2000])
                return row
            blocks = []
            for call in range(args.searches + 1):
                left = args.searches - call
                evidence = RESULTS.format(blocks="\n\n".join(blocks)) if blocks else ""
                result = ask(episode, qa, evidence, CAN_SEARCH.format(left=left) if left else MUST_ANSWER)
                row["calls"] += 1
                row["prompt_tokens"] += result["prompt_tokens"]
                row["completion_tokens"] += result["completion_tokens"]
                if result["error"]:
                    raise RuntimeError("reader: " + result["error"])
                kind, content = parse_reply(result["text"])
                if kind == "answer" or not left or not content:  # a search with none left is no answer
                    row.update(answer=content if kind == "answer" else "", raw=result["text"][:2000])
                    return row
                text = search(episode, content, condition, args.budget, args.url, call)
                row["searches"].append(content)
                row["evidence_tokens"] += count_tokens(text)
                blocks.append(f"### Search {call + 1}: {content}\n{text}")
        except Exception as caught:  # recorded, and retried on the next run
            row["error"] = f"{type(caught).__name__}: {caught}"[:500]
        return row

    with ThreadPoolExecutor(args.workers) as pool:
        for count, row in enumerate(pool.map(run, jobs), 1):
            with lock, out.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps(row, ensure_ascii=False) + "\n")
            if count % 25 == 0 or row["error"]:
                print(f"[{count}/{len(jobs)}] {row['condition']} searches {len(row['searches'])} "
                      f"{'ERROR ' + row['error'] if row['error'] else 'ok'}", flush=True)


if __name__ == "__main__":
    main()
