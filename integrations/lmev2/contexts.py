"""What each arm gives the reader for each question, under one budget (cl100k tokens of memory context).

    none     no memory ("(empty)", the official no_retrieval baseline)
    random   units in a seeded random order (the floor for any ranking)
    bm25     units ranked by BM25 (Okapi k1 1.5, b 0.75, word tokens) against the question
    dense    units ranked by Qwen3-Embedding-0.6B cosine to the question, with the official RAG baseline's
             query instruction
    cpc      units ranked by CPC-Mistral: unit embeddings computed once per haystack (each trajectory encoded
             in its own chunks, a state's units after a "State N:" line), then one query embedding per question

The question text is the query for every arm. Every ranked arm packs the same units the same way (greedy by
score; a trajectory's and a state's header are paid when their first unit is kept) and renders them the same
way (data.render). Rows keep the unit ids, the memory tokens, the query time, and whether every phrase of a
phrase-set answer appears in the context (a retrieval check that needs no reader). Index build times go to
index.jsonl (the ingestion cost of each arm).

    python -m integrations.lmev2.contexts --units logs_lmev2/units --out logs_lmev2/contexts.jsonl --arms none,random,bm25
"""

import argparse
import json
import math
import re
import time
import zlib
from collections import Counter
from pathlib import Path

import numpy as np

from integrations.amabench.data import count_tokens
from integrations.lmev2.data import load_questions, load_units, render, state_header, trajectory_header

ARMS = ("none", "random", "bm25", "dense", "cpc")
RAG_INSTRUCTION = "Given a question about past agent trajectories, retrieve relevant memory entries that help answer it."


def words(text: str) -> list[str]:
    return re.findall(r"\w+", text.lower())


class BM25:
    """Okapi BM25 over an inverted index (the scores of integrations.amabench.contexts.okapi_scores, which
    follows rank_bm25, computed term by term so that 10^5-10^6 units stay fast)."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75, epsilon: float = 0.25):
        self.n = len(docs)
        lengths = np.array([len(d) for d in docs], dtype=np.float64)
        average = lengths.mean() if self.n else 0.0
        self.norm = k1 * (1 - b + b * lengths / average) if average else np.full(self.n, k1)
        self.k1 = k1
        postings: dict[str, tuple[list[int], list[int]]] = {}
        for doc_id, doc in enumerate(docs):
            for term, tf in Counter(doc).items():
                ids, tfs = postings.setdefault(term, ([], []))
                ids.append(doc_id)
                tfs.append(tf)
        self.postings = {t: (np.array(i), np.array(f, dtype=np.float64)) for t, (i, f) in postings.items()}
        idf = {t: math.log(self.n - len(i) + 0.5) - math.log(len(i) + 0.5) for t, (i, _) in self.postings.items()}
        floor = epsilon * sum(idf.values()) / max(1, len(idf))
        self.idf = {t: v if v >= 0 else floor for t, v in idf.items()}

    def scores(self, query: list[str]) -> np.ndarray:
        out = np.zeros(self.n)
        for term in query:
            if term in self.postings:
                ids, tf = self.postings[term]
                out[ids] += self.idf[term] * tf * (self.k1 + 1) / (tf + self.norm[ids])
        return out


def pack(units: list[dict], metas: list[dict], scores, budget: int) -> list[int]:
    """Greedy by score (ties: earlier first) while the estimate fits, then drop the lowest-scored kept units
    until the rendered text is within the budget. Only the best 20,000 units are considered (a 4k budget holds a
    few hundred)."""
    scores = np.asarray(scores, dtype=np.float64)
    top = np.argsort(-scores, kind="stable")[:20000]
    opened_t, opened_s, kept, used = set(), set(), [], 0
    for index in top.tolist():
        unit = units[index]
        cost = unit["tokens"] + 3
        if unit["t"] not in opened_t:
            cost += count_tokens(trajectory_header(metas[unit["t"]])) + 2
        if (unit["t"], unit["s"]) not in opened_s:
            cost += count_tokens(state_header(metas[unit["t"]], unit["s"])) + 1
        if used + cost <= budget:
            kept.append(index)
            used += cost
            opened_t.add(unit["t"])
            opened_s.add((unit["t"], unit["s"]))
        if used >= budget - 5:
            break
    while kept and count_tokens(render(units, metas, kept)) > budget:
        kept.remove(min(kept, key=lambda i: (scores[i], -i)))
    return sorted(kept)


def answer_phrases(question: dict) -> list[str] | None:
    """The phrases of a phrase-set answer (None for multiple choice and judged questions)."""
    if not question["eval_function"].startswith("norm_phrase_set_match"):
        return None
    return [p.strip().lower() for p in re.split(r"[,;]", question["answer"]) if p.strip()]


def phrases_present(text: str, phrases: list[str] | None) -> bool | None:
    if phrases is None:
        return None
    flat = " ".join(text.lower().split())
    return all(" ".join(p.split()) in flat for p in phrases)


class CPCIndex:
    def __init__(self, units: list[dict], preset: str = "mistral", max_seq_length: int = 6144, half: bool = False,
                 **model):
        """`model` overrides the preset's base_model / lora_id / tokenizer_id (e.g. a CPC-trained Qwen). `half` keeps
        the unit vectors in float16 (Medium's 1.7M enterprise units: 8.8 GB instead of 17.6) and scores in float32
        chunks."""
        import torch

        from core.cpc_compressor import CPCCompressor

        self.torch = torch
        self.cpc = CPCCompressor(preset=preset, max_seq_length=max_seq_length, **model)._compressor
        texts, prefixes, groups = [], [], []
        previous = None
        for unit in units:
            key = (unit["t"], unit["s"])
            if key != previous and unit["s"] >= 0:
                prefixes.append(f"\nState {unit['s']}:\n")
            else:
                prefixes.append("\n")
            previous = key
            texts.append(unit["text"])
            groups.append(unit["t"])
        # one trajectory at a time, so memory holds one trajectory's chunks
        parts, start = [], 0
        while start < len(units):
            end = start
            while end < len(units) and units[end]["t"] == units[start]["t"]:
                end += 1
            parts.append(self.cpc.embed_units(texts[start:end], prefixes[start:end], groups[start:end])
                         .to(torch.float16 if half else torch.float32))
            start = end
        self.matrix = torch.cat(parts)
        del parts

    def scores(self, query: str) -> np.ndarray:
        q = self.cpc.embed_query(query).to(self.torch.float32).cpu()
        if self.matrix.dtype == self.torch.float32:
            return (self.matrix @ q).numpy()
        step = 1 << 18
        return np.concatenate([(self.matrix[i:i + step].float() @ q).numpy() for i in range(0, len(self.matrix), step)])


class DenseIndex:
    def __init__(self, units: list[dict], **model):
        import torch

        from integrations.replay.contexts import Dense

        self.torch = torch
        self.dense = Dense(task=RAG_INSTRUCTION, **model)
        self.matrix = self.dense.embed([u["text"] for u in units])

    def scores(self, query: str) -> np.ndarray:
        q = self.dense.embed([f"Instruct: {RAG_INSTRUCTION}\nQuery:{query}"])[0]
        return (self.matrix @ q).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--data", default="third_party/lmev2-data")
    parser.add_argument("--units", default="logs_lmev2/units")
    parser.add_argument("--tier", default="small")
    parser.add_argument("--out", default="logs_lmev2/contexts.jsonl")
    parser.add_argument("--arms", default="none,random,bm25")
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--domains", default="web,enterprise")
    parser.add_argument("--limit", type=int, default=0, help="only the first N questions of each domain")
    args = parser.parse_args()

    questions = load_questions(Path(args.data))
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["question_id"], r["arm"]) for r in map(json.loads, out.open(encoding="utf-8")) if not r["error"]}
    index_log = out.parent / "index.jsonl"
    for domain in args.domains.split(","):
        units, metas = load_units(Path(args.units), domain, args.tier)
        items = sorted((q for q in questions.values() if q["domain"] == domain and not q.get("image")),
                       key=lambda q: q["id"])
        if args.limit:
            items = items[:args.limit]
        for arm in args.arms.split(","):
            todo = [q for q in items if (q["id"], arm) not in done]
            if not todo:
                continue
            t0 = time.time()
            if arm == "bm25":
                index = BM25([words(u["text"]) for u in units])
            elif arm == "cpc":
                index = CPCIndex(units)
            elif arm == "dense":
                index = DenseIndex(units)
            else:
                index = None
            build = time.time() - t0
            with index_log.open("a", encoding="utf-8") as sink:
                sink.write(json.dumps({"domain": domain, "arm": arm, "units": len(units),
                                       "unit_tokens": sum(u["tokens"] for u in units),
                                       "build_seconds": round(build, 1)}) + "\n")
            print(f"{domain} {arm}: index over {len(units)} units built in {build:.0f}s; {len(todo)} questions",
                  flush=True)
            with out.open("a", encoding="utf-8") as sink:
                for count, q in enumerate(todo, 1):
                    row = {"question_id": q["id"], "domain": domain, "arm": arm, "budget": args.budget, "error": ""}
                    try:
                        start = time.perf_counter()
                        if arm == "none":
                            kept = []
                        elif arm == "random":
                            rng = np.random.default_rng(zlib.crc32(q["id"].encode()))
                            kept = pack(units, metas, rng.random(len(units)), args.budget)
                        elif arm == "bm25":
                            kept = pack(units, metas, index.scores(words(q["question"])), args.budget)
                        else:
                            kept = pack(units, metas, index.scores(q["question"]), args.budget)
                        row["query_ms"] = round(1000 * (time.perf_counter() - start), 1)
                        text = render(units, metas, kept)
                        row.update(kept=kept, tokens=count_tokens(text), trajectories=len({units[i]["t"] for i in kept}),
                                   answer_in_context=phrases_present(text, answer_phrases(q)))
                    except Exception as caught:  # recorded, and retried on the next run
                        row["error"] = f"{type(caught).__name__}: {caught}"[:500]
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
                    if row["error"] or count % 50 == 0:
                        print(f"  [{count}/{len(todo)}] {row['error'] or 'tokens ' + str(row.get('tokens'))}", flush=True)
            del index


if __name__ == "__main__":
    main()
