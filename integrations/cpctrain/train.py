"""CPC's training recipe (Liskavets et al., AAAI 2025; github.com/Workday/cpc) on a newer base model.

The recipe of configs/cpc-1.0-*.json and training/train.py, re-implemented for any Hugging Face decoder:
  - bidirectional attention (every layer's causal flag cleared, a full 4D mask; the LLM2Vec conversion);
  - LoRA r 16, alpha 32, dropout 0.05 on q/k/v/o/gate/up/down;
  - data: the released CQR set (deadcode99/CQR: WikiText contexts split into sentences, a question, the index of
    the sentence that answers it, mined negative sentences);
  - loss = MNTP + contrastive. Contrastive (HardNegativeNLLLoss, scale 20): the question, encoded alone and
    mean-pooled, against the positive sentence and 2 sampled negatives, each mean-pooled from ONE forward pass
    over the whole context, with every other example's sentences in the micro-batch as further negatives.
    MNTP: 80% of the context's tokens replaced by "_", each predicted from the previous position.
  - micro-batch 8, gradient accumulation 4 (32 per step), 132 steps (about one epoch), bf16, gradient
    checkpointing; Hugging Face Trainer defaults the configs leave unset: AdamW, lr 5e-5, linear decay.
Deviations: MNTP is computed on at most --mntp-positions masked positions per micro-batch (the full vocabulary
softmax over every masked token of 8 x 6k tokens does not fit), through the input embeddings (the embedding
models have no LM head; Qwen3 ties them). The adapter at step 0 is saved too (an untrained control: the base
model read bidirectionally and mean-pooled, as the CPC scorer reads it).

With --extra, rows of the same fields from another source (integrations/cpctrain/agentic.py: next-decision examples
from coding-agent runs) are added to CQR's train rows, each row's "split" field deciding train or val; their val rows
are scored on their own (val_acc_extra) beside CQR's (val_acc).

    python -m integrations.cpctrain.train --base Qwen/Qwen3-Embedding-0.6B --out logs_cpctrain/qwen3-emb-0.6b
"""

import argparse
import json
import math
import random
import time
from pathlib import Path

import torch
import torch.nn.functional as F

TARGETS = ["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"]


def read_rows(path: Path) -> list[dict]:
    if path.suffix == ".parquet":
        import pandas as pd

        return pd.read_parquet(path).to_dict("records")
    text = path.read_text(encoding="utf-8").strip()
    if text.startswith("["):
        return json.loads(text)
    return [json.loads(line) for line in text.splitlines() if line.strip()]


def load_cqr(cache: str | None) -> tuple[list[dict], list[dict]]:
    from huggingface_hub import snapshot_download

    root = Path(snapshot_download("deadcode99/CQR", repo_type="dataset", cache_dir=cache))
    files = sorted(p for p in root.rglob("*") if p.suffix in (".json", ".jsonl", ".parquet"))
    train = [r for p in files if "train" in p.name for r in read_rows(p)]
    val = [r for p in files if "val" in p.name for r in read_rows(p)]
    print(f"CQR files {[p.name for p in files]}: train {len(train)}, val {len(val)}", flush=True)
    return train, val


def local_path(model_id: str, cache: str | None) -> str:
    from huggingface_hub import snapshot_download

    if Path(model_id).exists():
        return model_id
    return snapshot_download(model_id, cache_dir=cache)


class Encoder:
    def __init__(self, base: str, device: str = "cuda:0"):
        from peft import LoraConfig, get_peft_model
        from transformers import AutoModel, AutoTokenizer

        self.device = device
        self.tok = AutoTokenizer.from_pretrained(base)
        self.tok.padding_side = "right"
        model = AutoModel.from_pretrained(base, dtype=torch.bfloat16, attn_implementation="sdpa")
        model.config.use_cache = False
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
        model.enable_input_require_grads()
        self.model = get_peft_model(model, LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, bias="none",
                                                      target_modules=TARGETS)).to(device)
        for p in self.model.parameters():
            if p.requires_grad:
                p.data = p.data.float()
        for module in self.model.modules():
            if hasattr(module, "is_causal"):
                module.is_causal = False
        self.mask_id = self.tok.convert_tokens_to_ids("_")
        if self.mask_id is None or self.mask_id == self.tok.unk_token_id:
            self.mask_id = self.tok("_", add_special_tokens=False)["input_ids"][0]

    def forward(self, ids: torch.Tensor, keep: torch.Tensor) -> torch.Tensor:
        """Hidden states with full (bidirectional) attention over the non-padding tokens."""
        mask = keep[:, None, None, :].expand(-1, 1, ids.shape[1], -1)
        with torch.autocast("cuda", dtype=torch.bfloat16):
            return self.model(input_ids=ids, attention_mask=mask).last_hidden_state.float()


def encode_context(tok, example: dict, rng: random.Random, max_len: int, negatives: int):
    """Token ids of the joined context and the token positions of the positive and sampled negatives."""
    segments = [str(s) for s in example["segments"]]
    starts, text = [], ""
    for s in segments:
        if text:
            text += " "
        starts.append((len(text), len(text) + len(s)))
        text += s
    pos = int(example["pos_sent_idx"])
    pool = [int(i) for i in example["neg_samples"] if 0 <= int(i) < len(segments) and int(i) != pos]
    if not pool or not 0 <= pos < len(segments):
        return None
    chosen = rng.sample(pool, min(negatives, len(pool)))
    while len(chosen) < negatives:
        chosen.append(rng.choice(pool))
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True, truncation=True, max_length=max_len)
    offsets = enc["offset_mapping"]
    spans = []
    for index in [pos] + chosen:
        a, b = starts[index]
        tokens = [i for i, (s, e) in enumerate(offsets) if e > a and s < b and (s, e) != (0, 0)]
        if not tokens:
            return None  # cut off by truncation
        spans.append(tokens)
    return enc["input_ids"], spans


def pad(seqs: list[list[int]], pad_id: int, device: str) -> tuple[torch.Tensor, torch.Tensor]:
    width = max(len(s) for s in seqs)
    ids = torch.full((len(seqs), width), pad_id, dtype=torch.long)
    keep = torch.zeros((len(seqs), width), dtype=torch.bool)
    for row, s in enumerate(seqs):
        ids[row, :len(s)] = torch.tensor(s)
        keep[row, :len(s)] = True
    return ids.to(device), keep.to(device)


def micro_batch_loss(enc: Encoder, batch: list[tuple], questions: list[str], args, rng: random.Random):
    tok, device = enc.tok, enc.device
    pad_id = tok.pad_token_id if tok.pad_token_id is not None else 0
    ids, keep = pad([b[0] for b in batch], pad_id, device)
    hidden = enc.forward(ids, keep)
    sentences = []  # per example: positive, then negatives
    for row, (_, spans) in enumerate(batch):
        for tokens in spans:
            sentences.append(F.normalize(hidden[row, tokens].mean(0), dim=0))
    n = len(batch)
    per = 1 + args.negatives
    pos = torch.stack(sentences[0::per])
    neg = torch.stack([s for i, s in enumerate(sentences) if i % per])
    q_ids, q_keep = pad([tok(q, add_special_tokens=False)["input_ids"] for q in questions], pad_id, device)
    q_hidden = enc.forward(q_ids, q_keep)
    q = F.normalize((q_hidden * q_keep[..., None]).sum(1) / q_keep.sum(1, keepdim=True), dim=-1)
    scores = q @ torch.cat([pos, neg]).T * args.scale
    contrastive = F.cross_entropy(scores, torch.arange(n, device=device))
    accuracy = (scores.argmax(1) == torch.arange(n, device=device)).float().mean().item()

    mntp = torch.zeros((), device=device)
    if args.mntp_weight > 0:
        candidates = keep.clone()
        candidates[:, 0] = False
        chosen = candidates & (torch.rand(candidates.shape, device=device) < args.mlm_probability)
        masked = ids.masked_fill(chosen, enc.mask_id)
        where = chosen.nonzero()
        if len(where) > args.mntp_positions:
            where = where[torch.randperm(len(where), device=device)[:args.mntp_positions]]
        m_hidden = enc.forward(masked, keep)
        before = m_hidden[where[:, 0], where[:, 1] - 1]
        weight = enc.model.get_input_embeddings().weight
        logits = before @ weight.float().T
        mntp = F.cross_entropy(logits, ids[where[:, 0], where[:, 1]])
    return args.mntp_weight * mntp + contrastive, contrastive.item(), mntp.item(), accuracy


def prepared(rows: list[dict], tok, rng: random.Random, args) -> list[tuple]:
    out = []
    for r in rows:
        item = encode_context(tok, r, rng, args.max_len, args.negatives)
        if item is not None:
            out.append((item[0], item[1], r["question"]))
    return out


@torch.no_grad()
def evaluate(enc: Encoder, val: list[tuple], args, rng: random.Random) -> dict:
    enc.model.eval()
    losses, accs = [], []
    for start in range(0, len(val) - args.micro + 1, args.micro):
        part = val[start:start + args.micro]
        _, c, _, a = micro_batch_loss(enc, [(p[0], p[1]) for p in part], [p[2] for p in part],
                                      argparse.Namespace(**{**vars(args), "mntp_weight": 0.0}), rng)
        losses.append(c)
        accs.append(a)
    enc.model.train()
    return {"val_contrastive": sum(losses) / max(1, len(losses)), "val_acc": sum(accs) / max(1, len(accs))}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--base", default="Qwen/Qwen3-Embedding-0.6B")
    parser.add_argument("--cache", default=None, help="Hugging Face cache for the base model and CQR")
    parser.add_argument("--out", required=True)
    parser.add_argument("--steps", type=int, default=132)
    parser.add_argument("--micro", type=int, default=8)
    parser.add_argument("--accum", type=int, default=4)
    parser.add_argument("--lr", type=float, default=5e-5)
    parser.add_argument("--max-len", type=int, default=6144)
    parser.add_argument("--negatives", type=int, default=2)
    parser.add_argument("--scale", type=float, default=20.0)
    parser.add_argument("--mlm-probability", type=float, default=0.8)
    parser.add_argument("--mntp-weight", type=float, default=1.0)
    parser.add_argument("--mntp-positions", type=int, default=2048)
    parser.add_argument("--extra", default=None, help="jsonl of extra rows with CQR's fields and a split field")
    parser.add_argument("--extra-val", type=int, default=400, help="at most this many extra val rows are scored")
    parser.add_argument("--no-cqr", action="store_true", help="train on the extra rows only")
    parser.add_argument("--seed", type=int, default=0)
    args = parser.parse_args()

    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    base = local_path(args.base, args.cache)
    train_rows, val_rows = load_cqr(args.cache)
    if args.no_cqr:
        train_rows = []
    extra_val_rows = []
    if args.extra:
        extra = read_rows(Path(args.extra))
        extra_train = [r for r in extra if r.get("split") != "val"]
        extra_val_rows = [r for r in extra if r.get("split") == "val"][:args.extra_val]
        print(f"extra rows {args.extra}: train {len(extra_train)}, val {len(extra_val_rows)}", flush=True)
        train_rows = train_rows + extra_train
    enc = Encoder(base)
    train, val = prepared(train_rows, enc.tok, rng, args), prepared(val_rows, enc.tok, rng, args)
    extra_val = prepared(extra_val_rows, enc.tok, rng, args)
    print(f"usable examples: train {len(train)} of {len(train_rows)}, val {len(val)} of {len(val_rows)}, "
          f"extra val {len(extra_val)}; mask token id {enc.mask_id}", flush=True)

    def scores() -> dict:
        row = evaluate(enc, val, args, rng)
        if extra_val:
            row.update({k + "_extra": v for k, v in evaluate(enc, extra_val, args, rng).items()})
        return row
    enc.model.save_pretrained(out / "step0")
    log = (out / "train_log.jsonl").open("a", encoding="utf-8")
    first = {"step": 0, **scores()}
    print(first, flush=True)
    log.write(json.dumps(first) + "\n")

    params = [p for p in enc.model.parameters() if p.requires_grad]
    optimizer = torch.optim.AdamW(params, lr=args.lr)
    schedule = torch.optim.lr_scheduler.LambdaLR(optimizer, lambda s: max(0.0, 1 - s / args.steps))
    order, cursor, t0 = list(range(len(train))), 0, time.time()
    rng.shuffle(order)
    enc.model.train()
    for step in range(1, args.steps + 1):
        stats = []
        for _ in range(args.accum):
            if cursor + args.micro > len(order):
                rng.shuffle(order)
                cursor = 0
            part = [train[i] for i in order[cursor:cursor + args.micro]]
            cursor += args.micro
            loss, c, m, a = micro_batch_loss(enc, [(p[0], p[1]) for p in part], [p[2] for p in part], args, rng)
            (loss / args.accum).backward()
            stats.append((c, m, a))
        torch.nn.utils.clip_grad_norm_(params, 1.0)
        optimizer.step()
        schedule.step()
        optimizer.zero_grad(set_to_none=True)
        row = {"step": step, "contrastive": sum(s[0] for s in stats) / len(stats),
               "mntp": sum(s[1] for s in stats) / len(stats), "acc": sum(s[2] for s in stats) / len(stats),
               "seconds": round(time.time() - t0), "peak_gib": round(torch.cuda.max_memory_allocated() / 2**30, 1)}
        if step % 33 == 0 or step == args.steps:
            row.update(scores())
            enc.model.save_pretrained(out / f"step{step}")
        if step % 10 == 0 or "val_acc" in row or step == 1:
            print(row, flush=True)
        log.write(json.dumps(row) + "\n")
        log.flush()
        if not math.isfinite(row["contrastive"]):
            raise SystemExit("loss is not finite")
    enc.model.save_pretrained(out / "final")
    print(f"done in {time.time() - t0:.0f}s -> {out / 'final'}", flush=True)


if __name__ == "__main__":
    main()
