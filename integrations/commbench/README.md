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

## Results (2026-12-01; Qwen3.5-9B, transformers 5.24.1, bf16, greedy, batch 1, one RTX 4090)

The release stores only each step's current turn, but their receiver is one conversation per task (ma_sequential.py:
`receiver_history` gets `receiver_input[:2000]` and the reply after every step, and is reset per task). `--history`
rebuilds the conversation from the stored inputs and replies. The rebuilt prompts then match their stored
`receiver_input_tokens` exactly on 480/480 records in every file checked.

| benchmark / arm | theirs | replay, current turn only | replay, `--history` | same hit/miss | ours - theirs, 95% CI over 24 tasks |
|---|---|---|---|---|---|
| ContextBench RO | 0.633 | 0.469 | 0.619 | 96.9% | -1.5 [-2.7, -0.2] |
| ContextBench MA (80B) | 0.775 | 0.773 | 0.775 | 99.2% | 0.0 |
| RepoBench RO | 0.642 | - | 0.675 | 92.1% | +3.3 [+0.4, +7.3] |
| RepoBench MA (80B) | 0.833 | - | 0.829 | 99.2% | -0.4 [-1.0, 0.0] |

- Without the history, RO loses 16 points, while MA barely moves (the message fixes the answer).
- The remaining gaps (a few points, with opposite signs on the two benchmarks, mostly from two tasks on RepoBench) are
  engine-level: even on identical step-0 prompts, 10 of 24 RO predictions differ, mostly through invalid JSON
  (`"rationale": The ...`), which their outputs show too, though less often. flash-linear-attention kernels did not change this.
- Message gain (MA - RO), 95% bootstrap CI over the 24 tasks, plus a sign test on tasks (MA better / worse):

  | | ours | theirs |
  |---|---|---|
  | ContextBench | +15.6 [-4.6, +35.4]; 15/2 tasks, p 0.002 | +14.2 [-6.2, +34.0]; 10/2, p 0.039 |
  | RepoBench | +15.4 [-6.5, +37.1]; 10/4, p 0.18 | +19.2 [-3.5, +41.9]; 12/5, p 0.14 |

  The gain replicates in size, but with 24 tasks of 20 near-identical steps, the mean-gain CI includes 0 in their own
  data on both benchmarks, and on RepoBench the per-task sign test is not significant either.

```
python -m integrations.commbench.replay --data data/commbench/contextbench/qwen-receiver-only.jsonl \
    --out logs/commbench/contextbench_ro.jsonl --engine vllm
```
