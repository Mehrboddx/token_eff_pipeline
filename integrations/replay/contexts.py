"""The memory each arm supplies for one event, under one history budget (cl100k tokens).

    event_only  nothing: the event alone
    recent      the latest records that fit (the stand-in for current-session context)
    random      units in a seeded random order (the floor for any ranking)
    bm25        units ranked by BM25 (Okapi, word tokens) against the event
    dense       units ranked by cosine similarity to the event, Qwen3-Embedding-0.6B (GPU)
    cpc         units ranked by CPC-Mistral: the compressor service's /score with Provence weight 0
    cpcq*       the same with a CPC-trained newer base loaded by the service (compress_server --cpc-base,
                --cpc-lora), e.g. cpcq4b for Qwen3-Embedding-4B
    cpc_fusion  CPC + Provence fused at the service's weight (the secondary scorer comparison)
    provence    Provence alone (the service's /score with Provence weight 1): the control that says whether
                a cpc_fusion gain comes from CPC or from Provence
    full        every record; acted on only where the rendered history fits the acting model's window

Every ranked arm uses the same units (each record's lines and sentences, built as the compressor service
builds them), the same greedy packing (a record's header is paid once, when its first unit is kept) and the
same rendering: kept records in time order under "[time · source · author]", "…" where lines of a record are
left out. Only the ranking differs. The query is the event's text. Rows store the kept unit ids, not the
text; act.py renders the same text again from the fixture.

    python -m integrations.replay.contexts --fixtures logs_replay/fixtures.jsonl --out logs_replay/contexts.jsonl \
        --arms recent,random,bm25,cpc,cpc_fusion --url http://127.0.0.1:8765
"""

import argparse
import json
import random
import re
import time
import urllib.request
import zlib
from pathlib import Path

from integrations.amabench.data import count_tokens
from integrations.replay.generate import header, render_full, side_records

ARMS = ("event_only", "recent", "random", "bm25", "dense", "cpc", "cpc_fusion", "provence", "full")
RANKED = ("recent", "random", "bm25", "dense", "cpc", "cpc_fusion", "provence")
DENSE_MODEL = "Qwen/Qwen3-Embedding-0.6B"
DENSE_TASK = "Given an event from a project's tools, retrieve earlier project records needed to act on it"


def build_units(records: list[dict]) -> list:
    from integrations.cooperbench.compress_server import units_with_indents

    entries = [{"role": "user", "text": r["text"]} for r in records]
    return units_with_indents(entries, count_tokens, dedupe=False)[0]


def render(records: list[dict], units: list, kept: list[int]) -> str:
    by_record: dict[int, list] = {}
    for index in sorted(kept):
        by_record.setdefault(units[index].entry_index, []).append(units[index])
    blocks = []
    for record_index in sorted(by_record):
        lines, previous = [], None
        for unit in by_record[record_index]:
            if previous is not None and unit.id != previous + 1:
                lines.append("…")
            lines.append(unit.text)
            previous = unit.id
        blocks.append(header(records[record_index]) + "\n" + "\n".join(lines))
    return "\n\n".join(blocks)


def pack(records: list[dict], units: list, scores: list[float], budget: int) -> list[int]:
    """Greedy by score (ties: later first) while the estimate fits, then drop the lowest-scored kept units
    until the rendered text is within the budget."""
    head = {}
    order = sorted(range(len(units)), key=lambda i: (-scores[i], -i))
    kept, used = set(), 0
    for i in order:
        record_index = units[i].entry_index
        if record_index not in head:
            cost = units[i].tokens + count_tokens(header(records[record_index])) + 3
        else:
            cost = units[i].tokens + 3  # the newline and a possible "…" line
        if used + cost <= budget:
            kept.add(i)
            used += cost
            head[record_index] = True
    while kept and count_tokens(render(records, units, list(kept))) > budget:
        kept.remove(min(kept, key=lambda i: (scores[i], i)))
    return sorted(kept)


def okapi(docs: list[list[str]], query: list[str]) -> list[float]:
    from integrations.amabench.contexts import okapi_scores

    return okapi_scores(docs, query)


def service_scores(url: str, records: list[dict], query: str, selection: dict) -> list[float]:
    payload = {"entries": [{"role": "user", "text": r["text"]} for r in records], "query": query,
               "selection": selection}
    request = urllib.request.Request(url.rstrip("/") + "/score", data=json.dumps(payload).encode(),
                                     headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(request, timeout=3600) as reply:
        return [unit["score"] for unit in json.loads(reply.read())["units"]]


class Dense:
    """Qwen3-Embedding-0.6B: last-token pooling, the query with its instruction, unit embeddings cached by
    text (the two sides and the sizes of a pair share almost all of their units)."""

    def __init__(self, device: str = "cuda:0", task: str = DENSE_TASK, model: str = DENSE_MODEL):
        import os

        import torch
        from transformers import AutoModel, AutoTokenizer

        cache = os.environ.get("DENSE_CACHE")  # a cache this experiment owns (the shared one is read-only here)
        self.torch, self.device = torch, device
        # fp16 as in every earlier run of the 0.6B; bf16 for larger bases, whose activations can overflow fp16
        dtype = torch.float16 if model == DENSE_MODEL else torch.bfloat16
        self.tok = AutoTokenizer.from_pretrained(model, padding_side="left", cache_dir=cache)
        self.model = AutoModel.from_pretrained(model, dtype=dtype, cache_dir=cache).to(device).eval()
        self.cache: dict[str, object] = {}
        self.task = task

    def embed(self, texts: list[str]):
        torch = self.torch
        out = []
        for start in range(0, len(texts), 64):
            enc = self.tok(texts[start:start + 64], padding=True, truncation=True, max_length=512,
                           return_tensors="pt").to(self.device)
            with torch.inference_mode():
                hidden = self.model(**enc).last_hidden_state[:, -1]
            out.append(torch.nn.functional.normalize(hidden.float(), dim=-1).cpu())
        return torch.cat(out) if out else torch.zeros((0, 1))

    def scores(self, query: str, texts: list[str]) -> list[float]:
        missing = [t for t in dict.fromkeys(texts) if t not in self.cache]
        if missing:
            for text, vector in zip(missing, self.embed(missing)):
                self.cache[text] = vector
        if len(self.cache) > 200_000:
            self.cache.clear()
        q = self.embed([f"Instruct: {self.task}\nQuery:{query}"])[0]
        matrix = self.torch.stack([self.cache[t] for t in texts])
        return (matrix @ q).tolist()


def evidence_found(text: str, groups: list[list[str]]) -> bool:
    return all(any(sentence in text for sentence in group) for group in groups)


def arm_scores(arm: str, fixture: dict, side: str, units: list, query: str, url: str, dense) -> list[float]:
    if arm == "recent":
        return [float(u.id) for u in units]
    if arm == "random":
        rng = random.Random(zlib.crc32(f"{fixture['pair_id']}|{fixture['size']}|{side}".encode()))
        return [rng.random() for _ in units]
    if arm == "bm25":
        return okapi([re.findall(r"\w+", u.text.lower()) for u in units], re.findall(r"\w+", query.lower()))
    if arm == "dense":
        return dense.scores(query, [u.text for u in units])
    records = side_records(fixture, side)
    selection = {"cpc": {"provence_weight": 0.0}, "provence": {"provence_weight": 1.0}}.get(arm, {})
    if arm.startswith("cpcq"):
        selection = {"provence_weight": 0.0}
    scores = service_scores(url, records, query, selection)
    if len(scores) != len(units):
        raise RuntimeError(f"service returned {len(scores)} units, expected {len(units)}")
    return scores


def build_row(fixture: dict, side: str, arm: str, budget: int, url: str, dense, full_max: int) -> dict:
    records = side_records(fixture, side)
    query = fixture["event"]["text"]
    groups = fixture["sides"][side]["evidence"]
    row = {"pair_id": fixture["pair_id"], "size": fixture["size"], "side": side, "arm": arm, "budget": budget,
           "error": "", "ms": None}
    start = time.perf_counter()
    try:
        if arm == "event_only":
            text, kept = "", []
        elif arm == "full":
            text, kept = render_full(records), None
        else:
            units = build_units(records)
            scores = arm_scores(arm, fixture, side, units, query, url, dense)
            kept = pack(records, units, scores, budget)
            text = render(records, units, kept)
            row["units_in"] = len(units)
        row["ms"] = round(1000 * (time.perf_counter() - start), 1)
        row["kept"] = kept
        row["tokens"] = count_tokens(text)
        row["fits"] = arm != "full" or row["tokens"] <= full_max
        row["evidence"] = evidence_found(text, groups) if groups else None
        row["records_kept"] = len(re.findall(r"^\[\d{4}-\d\d-\d\d \d\d:\d\d · ", text, re.MULTILINE))
    except Exception as caught:  # recorded, and retried on the next run
        row["error"] = f"{type(caught).__name__}: {caught}"[:500]
    return row


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--fixtures", default="logs_replay/fixtures.jsonl")
    parser.add_argument("--out", default="logs_replay/contexts.jsonl")
    parser.add_argument("--arms", default="event_only,recent,random,bm25,full")
    parser.add_argument("--budget", type=int, default=4000)
    parser.add_argument("--full-max", type=int, default=30000, help="cl100k tokens of history the actor can read")
    parser.add_argument("--url", default="http://127.0.0.1:8765")
    parser.add_argument("--sizes", default="", help="only these sizes (default: all)")
    parser.add_argument("--limit", type=int, default=0, help="only the first N pairs")
    args = parser.parse_args()

    arms = args.arms.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    done = set()
    if out.exists():
        done = {(r["pair_id"], r["size"], r["side"], r["arm"]) for r in map(json.loads, out.open(encoding="utf-8"))
                if not r["error"]}
    sizes = {int(s) for s in args.sizes.split(",") if s}
    dense = Dense() if "dense" in arms else None
    pairs, count, errors, t0 = set(), 0, 0, time.time()
    with Path(args.fixtures).open(encoding="utf-8") as source, out.open("a", encoding="utf-8") as sink:
        for line in source:
            fixture = json.loads(line)
            if sizes and fixture["size"] not in sizes:
                continue
            pairs.add(fixture["pair_id"])
            if args.limit and len(pairs) > args.limit:
                break
            for side in ("A", "B"):
                for arm in arms:
                    if (fixture["pair_id"], fixture["size"], side, arm) in done:
                        continue
                    row = build_row(fixture, side, arm, args.budget, args.url, dense, args.full_max)
                    sink.write(json.dumps(row) + "\n")
                    sink.flush()
                    count += 1
                    errors += bool(row["error"])
                    if row["error"] or count % 100 == 0:
                        print(f"[{count}] {time.time() - t0:.0f}s {fixture['pair_id']} {fixture['size']} {side} {arm} "
                              f"{row['error'] or 'tokens ' + str(row.get('tokens'))}", flush=True)
    print(f"contexts done: {count} rows, {errors} errors, {time.time() - t0:.0f}s", flush=True)


if __name__ == "__main__":
    main()
