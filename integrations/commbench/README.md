# Replication of Xie et al., "Bayes-Sufficient Compression Is Not Enough" (NeurIPS 2026)

Step 1 (this folder): replay their receiver on their released inputs.

- `data/commbench/<benchmark>/qwen-receiver-only.jsonl` and `qwen-ma-9B-from-80B.jsonl` are copied unchanged from
  github.com/Yydc/Communication (commit 64e3bef, MIT License, `data/commbench/LICENSE`). Each record holds the exact
  receiver input: local observation, either no message (RO) or the stored 128-token message from the 80B sender
  (MA), and the candidate lists.
- `scoring.py` copies their output parser, near-miss matcher and exact-match hit rule, along with their receiver
  system prompt. Run on their stored outputs, it gives back their stored `hit_joint` on 100% of records in every
  released file (checked 2026-12-01).
- `replay.py` sends each stored input to Qwen/Qwen3.5-9B (their receiver) at temperature 0 with up to 4,096 new
  tokens, using the default chat template with thinking on. Their stored outputs have about 1.8 characters per
  output token and contain no think tags, so the thinking was generated and then stripped. The script scores the
  output and writes each record with our hits next to theirs.

The single-full context and the senders cannot be rerun from the release, because the full context C is not
published. Those arms need C rebuilt from the public sources (step 2).

Released hit_joint to reproduce (receiver-only / MA from 80B): ContextBench 0.633 / 0.775, RepoBench 0.642 / 0.833.

```
python -m integrations.commbench.replay --data data/commbench/contextbench/qwen-receiver-only.jsonl \
    --out logs/commbench/contextbench_ro.jsonl --engine vllm
```
