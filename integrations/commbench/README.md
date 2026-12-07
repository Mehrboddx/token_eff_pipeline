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

## Step 2: new senders into their receiver (RepoBench, 2026-12-02)

`senders.py` rebuilds the sender's full context C, `replay.py --online --messages` runs their receiver on each new
sender's messages, `analyze.py` compares the arms, and `scripts/commbench_step2.sh` / `commbench_step2b.sh` are the
GPU-1 queues.

**C.** RepoBench's 24 instances are rows 0-23 of `tianyang/repobench_python_v1.1` (split `cross_file_first`); the
repository, target file and gold snippet path match on all 24. Their 80B sender's messages quote the next line and
the snippets' code, so C is the row: imports, every cross-file snippet with its path, the current file and the next
line. The receiver's view, its prompt, the candidate list and the 448-character message limit (their B = 128 at 3.5
characters per token) are unchanged.

**Receiver loop.** A new sender has no stored receiver replies, so `--online` builds the conversation from the
receiver's own replies (their `receiver_history`: input[:2000] plus the visible reply), steps in order. The two
baselines were rerun the same way: receiver-only online 0.667 (0.675 with their stored history), 80B online 0.831
(0.829).

**Senders** (all at most 448 characters):

| arm | what is sent |
|---|---|
| `cpc_plain` | our system as it is: CPC + Provence fusion (W 0.25) ranks the lines of C against the receiver's view; the top lines in their original order |
| `cpc_handoff` | our version for an agent pipeline, following the paper: the query is the receiver's pending decision (its view) plus the sender's latest state (the last entry of C); every kept line is labelled with the artifact it came from; the message opens with the candidate artifacts ranked by their best line's score (decision first) |
| `bm25_handoff` | the same, BM25 ranking |
| `random_handoff` | the same, random ranking (format without selection) |
| `hybrid_handoff` | the same, CPC + Provence + BM25 (BM25 weight 0.5, fixed before its result was seen); added after BM25 beat CPC |
| `llm_gemini` | their sender prompt and loop (canonical JSON, per-instance sender history), Gemini 2.5 Flash instead of their Qwen3-Next-80B |
| `llm_gemini_stateless` | the same prompt, one message per instance, no sender history |

**Results** (hit_joint over 480 steps; difference from receiver-only online, 95% bootstrap CI over the 24 tasks,
tasks better/worse):

| arm | hit_joint | vs receiver-only |
|---|---|---|
| receiver-only (online) | 0.667 | |
| their 80B sender (stored messages, online) | 0.831 | +16.5 [-6.7, +39.0], 11/4 |
| `cpc_plain` | 0.556 | -11.0 [-30.8, +8.8], 7/9 |
| `cpc_handoff` | 0.781 | +11.5 [-15.6, +38.1], 11/7 |
| `bm25_handoff` | 0.881 | +21.5 [+2.9, +41.0], 10/3 |
| `random_handoff` (rerun with the history fix) | 0.481 | -18.5 [-44.8, +7.7], 8/11 |
| `hybrid_handoff` | 0.838 | +17.1 [-5.8, +39.2], 11/4 |
| `llm_gemini` (their loop, with sender history) | 0.646 | -2.1 [-24.4, +21.0], 8/12 |
| `llm_gemini_stateless` | 0.958 | +29.2 [+13.7, +46.5], 11/1 |

Paired comparisons (same statistics):

| comparison | difference | tasks better/worse, sign p |
|---|---|---|
| `cpc_handoff` - `cpc_plain` (the handoff design) | +22.5 [-0.6, +44.8] | 11/4, p 0.12 |
| `cpc_handoff` - `random_handoff` (CPC's selection) | +30.0 [+4.6, +54.0] | 12/3, p 0.04 |
| `cpc_handoff` - their 80B sender | -5.0 [-22.1, +11.9] | 5/7, p 0.77 |
| `hybrid_handoff` - `cpc_handoff` | +5.6 [-7.7, +20.0] | 5/2, p 0.45 |
| `hybrid_handoff` - their 80B sender | +0.6 [-15.4, +16.2] | 7/4, p 0.55 |
| `bm25_handoff` - `cpc_handoff` | +10.0 [-9.6, +29.6] | 7/3, p 0.34 |
| `bm25_handoff` - their 80B sender | +5.0 [-8.3, +19.0] | 7/3, p 0.34 |
| `llm_gemini_stateless` - their 80B sender | +12.7 [+1.7, +26.2] | 7/1, p 0.07 |
| `llm_gemini_stateless` - `llm_gemini` (sender history) | +31.2 [+15.8, +47.7] | 15/0, p < 0.001 |

The candidate artifact each handoff ranking puts first is the gold one on 19/24 tasks (CPC), 22/24 (hybrid), 23/24
(BM25) and 14/24 (random); `cpc_plain` never keeps the next line or names the gold path.

**Their loss terms** (steps; `analyze.py` loss split): when the message points to the gold artifact, the receiver acts
on it 399/402 times for their 80B JSON decision and 460/460 for stateless Gemini, but 419/460 (BM25), 378/440
(hybrid), 334/380 (CPC) and 183/280 (random) for the extractive handoffs. So the extractive messages lose on both
terms: externalization (a wrong artifact ranked first on some tasks) and absorption (a ranked list with quoted lines is
followed less reliably than a stated decision, and less still when the quoted lines are not the relevant ones).

**Probe selector** (their gain - tax rule, simplified: one no-message receiver probe, and the message is sent only
when the probe's answer differs from the artifact the message points to): `cpc_handoff` 0.863 (message on 239/480
steps), `hybrid_handoff` 0.919 (194), `bm25_handoff` 0.908 (180), their 80B sender 0.835 (218). These combine records
from the receiver-only and message runs, so the receiver's conversation is not the one it would have had: an
estimate, not a run.

**Findings**

1. Their point holds for our compressor: sent as it is, the CPC excerpt costs the receiver 11 points. It is
   relevant to the receiver's view but carries neither the line being written nor the artifact names, so it cannot
   be turned into an action.
2. The handoff design fixes that (+22.5 over `cpc_plain` on the same CPC scores), and CPC's selection matters inside
   it (+30.0 over random lines in the same format): unlike HSC-Bench and MemoryArena, the selection beats random here.
3. Our sender does not beat theirs. `cpc_handoff` is 5 points below their 80B sender and `hybrid_handoff` equals it
   (+0.6), both within noise, with no LLM call. On this code benchmark BM25 ranks the artifacts best (the gold file
   is the one that defines the identifier in the next line), so the hybrid is better than CPC alone and BM25 is
   better than both; none of these differences is significant over 24 tasks.
4. A strong LLM sender without sender history is best (0.958). With their per-instance sender history, the same model
   reads the 20 repeated steps as progress and moves from `read` to `edit` (it names the gold artifact on 22/24 tasks
   at step 0 and 5/24 by step 19), and falls to 0.646. Their 80B sender drifts the same way on a few tasks.

**Limits.** One benchmark of 24 tasks with 20 near-identical steps each; C is rebuilt, not theirs; Gemini 2.5 Flash
stands in for their 80B sender; `hybrid_handoff` was added after `bm25_handoff` was seen (its weight was fixed before
its own result); the selector numbers are estimates. In the first queue, unclosed thinking was kept in the receiver
history; `--online` now keeps the visible reply only, `random_handoff` was rerun (0.487 before), and the other arms
had no step after a capped reply. Gemini spend: $2.54 (including two discarded runs).

## Step 3: the same handoff on agent memory (AMA-Bench, 2026-12-03)

AMA-Bench asks questions about long agent trajectories (median about 25k tokens). In `integrations/amabench/handoff.py`,
a sender reads the trajectory, or a saved 4k excerpt of it from the earlier AMA-Bench run, and writes a message of at
most B = 128 cl100k tokens per question. The prompt follows theirs: the answer first, then the evidence. A receiver
that never sees the trajectory then answers from the task, the question and the message.

Both the sender and the receiver are Gemini 3.5 Flash-Lite, and the judge is Gemini 3.6 Flash with the reference prompt,
as in the earlier AMA-Bench runs.

Senders:
- `h_act_cpc`: reads the action log plus CPC-selected observation lines (4k).
- `h_act_random`: the same layout with random observation lines.
- `h_full_batch`: reads the whole trajectory once per episode and writes one message for each of the 12 questions.

`ro` has no message. The direct-reading rows (`act_cpc`, `full`, ...) are the earlier runs on the same questions.

**Held-out** (36 episodes, 6 per domain, seed 1, never used in design; 432 questions; 95% CI by episode bootstrap;
`logs_ama/handoff_heldout_score.txt`):

| receiver gets | accuracy | sender input per question |
|---|---|---|
| nothing (`ro`) | 0.273 | - |
| message, sender read random 4k (`h_act_random`) | 0.433 | 5.1k |
| message, sender read CPC 4k (`h_act_cpc`) | 0.512 [.451, .572] | 5.1k |
| message, sender read everything once (`h_full_batch`) | 0.579 | 6.4k (whole trajectory / 12) |
| the CPC 4k excerpt itself (`act_cpc`) | 0.588 | - |
| the whole trajectory itself (`full`) | 0.632 | - |

Paired differences:
- `h_act_cpc` - `h_act_random`: +0.079 [+0.025, +0.132]
- `h_act_cpc` - `h_full_batch`: -0.067 [-0.127, -0.007]
- `h_act_cpc` - `act_cpc`: -0.076 [-0.120, -0.035]
- `h_full_batch` - `full`: -0.053 [-0.109, +0.000]

The smoke run on 6 pilot episodes (72 questions) also had a sender that read the whole trajectory for every question
(`h_full`, 54k tokens per question): 0.514, against 0.556 for `h_act_cpc` and 0.597 for `h_full_batch`. That is too
few questions to separate them.

**Findings**

1. CPC's selection helps the sender, as it helps a reader: +7.9 points over random lines, the same gap as direct
   reading (`act_cpc` - `act_random` +7.9 on these questions).
2. The message costs 5 to 8 points against reading the same input directly. There is no receiver tax to save here,
   because the receiver is the same model, so this is the paper's externalization loss alone.
3. A sender that reads the whole trajectory once per episode beats the CPC sender at about the same input per
   question, because its read is shared by 12 questions. CPC is the cheaper sender only when the full read cannot be
   shared (one question per trajectory) or does not fit; the smoke result points that way but is not tested.

**Limits.** 36 episodes; one model family for sender, receiver and judge; `h_full` was not run held-out because a full
read per question would cost about $36 (Vertex reported no prefix-cache hits). AMA-Bench handoff spend: about $5.7;
with step 2, about $8.2 of the $10 cap.

## Step 4: evidence on demand (AMA-Bench, 2026-12-04)

`integrations/amabench/evidence.py`. Instead of the fixed 4k excerpt (`act_cpc`, selected once with the question as the query), the receiver gets
the question and the action log and may search the trajectory itself: up to 3 queries of its own, each returning
1,300 tokens of observation lines picked by CPC (`ev_cpc`), BM25 (`ev_bm25`) or at random (`ev_random`). `q_cpc` is
one CPC selection made with the question as the query, at the same 3,900 tokens, with no search step. Reader Gemini
3.5 Flash-Lite, judge Gemini 3.6 Flash, as before.

**Held-out** (12 episodes, 2 per domain, seed 2, trajectories up to 150k tokens; 144 questions;
`logs_ama/evidence_heldout_score.txt`):

| reader gets | accuracy |
|---|---|
| searches through CPC (`ev_cpc`) | 0.285 |
| searches through BM25 (`ev_bm25`) | 0.312 |
| searches through random lines (`ev_random`) | 0.319 |
| one CPC selection with the question (`q_cpc`) | 0.354 |
| fixed CPC 4k excerpt + action log (`act_cpc`) | 0.521 |
| whole trajectory (`full`) | 0.493 |

Paired differences: `ev_cpc` - `ev_random` -0.035 [-0.146, +0.069]; `ev_cpc` - `q_cpc` -0.069 [-0.167, +0.028];
`ev_cpc` - `act_cpc` -0.236 [-0.340, -0.125]; `q_cpc` - `act_cpc` -0.167 [-0.236, -0.083].

**Findings.** A negative result. Letting the reader search is far worse than handing it the fixed excerpt, and which
selector serves the searches makes no measurable difference. Likely reasons, from the transcripts: the reader usually
answers after one or two searches, so it sees about 2.6k tokens of evidence instead of 4k; many queries name a step
or quote an action, and CPC ranks lines by their text, in which the step number does not appear (it is only in the
header), while BM25 scores whole steps including "Step N"; and `q_cpc` shows the evidence without the action log,
which `act_cpc` has. CPC's value here is as a fixed excerpt chosen once for the question, not as a search
engine the reader drives. Spend about $1.3.

## Step 5: a same-layout BM25 control for AMA-Bench (2026-12-04)

The AMA-Bench reader result behind steps 3 and 4 (`act_cpc`, the action log plus CPC-selected observation lines at
4k) was compared with BM25 only in BM25's own layout, without the action log. `act_bm25` (`integrations/amabench/
contexts.py`) is the `act_cpc` layout with the observation lines ranked by BM25 against the question instead: the
same units, packing and rendering, Okapi BM25 over word tokens (stronger than the reference whitespace split), CPU
only. Reader Gemini 3.5 Flash-Lite, judge Gemini 3.6 Flash, as in the full run; `logs_ama/score_act_bm25.txt`.

**Held-out** (160 episodes, 1,920 questions, 95% CI by episode bootstrap):

| reader gets (4k) | accuracy |
|---|---|
| BM25 steps, no action log (`bm25`) | 0.484 |
| action log + random lines (`act_random`) | 0.545 |
| action log only (`actions`) | 0.549 |
| action log + BM25 lines (`act_bm25`) | 0.588 [.559, .615] |
| action log + CPC lines (`act_cpc`) | 0.599 [.572, .627] |
| whole trajectory (`full`, 25k median) | 0.651 |

Paired: `act_cpc` - `act_bm25` +0.012 [-0.007, +0.032]; `act_bm25` - `actions` +0.038 [+0.013, +0.064];
`act_bm25` - `act_random` +0.043 [+0.022, +0.064].

**Finding.** Most of CPC's gain on AMA-Bench is from selecting observation lines at all, in a layout that keeps the
action log; BM25 does nearly as well. CPC's remaining edge (+1.2) is not significant. The earlier +13.9 over BM25
(pilot) compared layouts, not rankers. CPC is ahead on causal questions (B, +3.9) and TEXT2SQL (+3.5); BM25 on state
questions (C, +3.1). Spend about $3.5.

## Step 6: Qwen3.5-9B in every role (AMA-Bench, local GPU, 2026-12-04)

`integrations/amabench/local.py`, `scripts/amabench_local.sh`. The paper's receiver model, Qwen3.5-9B, is sender,
receiver, reader and judge on server GPU 1, with no API calls. Held-out sample: 24 episodes (4 per domain, seed 3),
288 questions; 248 questions in 22 episodes were judged under all 12 conditions (`logs_ama/local/score.txt`).
`full` is the trajectory cut to a 32k Qwen-token window (first 70% + last 30%); the 4k inputs are the saved contexts.
`bm25` here is the reference BM25 context (whole steps, no action log), not the same-layout `act_bm25`.

| input | read directly | via a 9B sender (<=128 tokens) |
|---|---|---|
| none | - | 0.278 |
| `trunc` (first 4k) | 0.452 | 0.399 |
| `bm25` (reference) | 0.411 | 0.427 |
| `act_random` | 0.500 | 0.440 |
| `act_cpc` | 0.524 [.432, .614] | 0.524 [.436, .611] |
| `full` (32k window) | 0.532 | 0.536 |
| `full`, read once for 12 questions | - | 0.540 |

Paired: reader `act_cpc` - `full` -0.008 [-0.077, +0.058]; - `act_random` +0.024 n.s.; - `bm25` +0.113
[+0.056, +0.171]. Sender `act_cpc` - `act_random` +0.085 [+0.023, +0.159]; - `full` -0.012 n.s. The 9B judge agrees
with the Gemini judge on 82.0% of 400 graded answers (yes rate 0.512 vs 0.517).

**Finding.** For a 9B model the 4k CPC context, read or sent, is level with an 8x larger window, and the CPC
sender beats a random-lines sender. The BM25 comparison is layout against layout, so it is not a ranker claim.

## Step 7: Squeez tool-output pruning (2026-12-04)

`integrations/squeez/run.py`, `scripts/squeez_queue.sh` (`logs_squeez/score_test.txt`). Squeez (arXiv 2604.04979)
test set: 618 tool outputs from coding-agent runs over 25 tool types (51 with no relevant line); median 206 lines
(p90 501, max 1,336), gold median 7 lines (4.6%). Every ranker keeps max(1, int(lines * 0.1)) lines (median 20),
the paper's cut for its baselines; metrics follow the paper (stripped predictions vs unstripped gold), and our BM25,
random, first-N and last-N reproduce its Table 4 exactly. 95% CIs: paired bootstrap over the 618 examples.

| ranker | precision | recall | fuzzy F1 |
|---|---|---|---|
| random | 0.074 | 0.101 | 0.199 |
| BM25 | 0.128 | 0.217 | 0.232 |
| Provence only | 0.150 | 0.297 | 0.311 |
| CPC only | 0.150 | 0.307 | 0.268 |
| CPC fusion (W 0.25) | 0.180 | 0.367 | 0.309 |
| hybrid (+ BM25, weight 0.5) | 0.205 | 0.423 | 0.330 |
| paper: Qwen 3.5 35B-A3B zero-shot | - | 0.75 | - |
| paper: Squeez-2B (fine-tuned) | 0.80 | 0.86 | 0.80 |

Paired recall: CPC fusion - BM25 +0.150 [+0.121, +0.177] (293 outputs better, 70 worse); - Provence only +0.070
[+0.044, +0.096]; - CPC only +0.060 [+0.044, +0.076]; hybrid - CPC fusion +0.056 [+0.037, +0.075]. Fuzzy F1: CPC
fusion - BM25 +0.077 [+0.058, +0.095]. By tool, CPC fusion vs BM25 recall: read_file 0.36 vs 0.13 (211), grep 0.55 vs
0.19 (74), git_log 0.52 vs 0.64 (47).

**Finding.** The first task where CPC clearly beats BM25 at the same budget, and the fusion beats each scorer alone.
A model trained for the task (Squeez-2B, recall 0.86) is far ahead. The first queue failed before scoring (HF cache
not writable from the container; fixed in f405a4e).

## Step 8: AMA-Bench budget sweep to 16k (2026-12-04)

`scripts/amabench_sweep.sh` (`logs_ama/score_sweep.txt`). `act_cpc` and `act_bm25` rebuilt at a 16,000-token budget
on the local run's held-out sample (24 episodes, 288 questions). Reader Gemini 3.5 Flash-Lite, judge Gemini 3.6 Flash.

| condition | tokens (median) | accuracy |
|---|---|---|
| `act_bm25` 4k | 3,993 | 0.580 |
| `actions` | 1,708 | 0.601 |
| `act_cpc` 4k | 3,993 | 0.604 |
| `act_bm25_16k` | 15,989 | 0.639 |
| `full` | 24,823 | 0.656 |
| `act_cpc_16k` | 15,989 | 0.670 [.608, .733] |

Paired: `act_cpc_16k` - `act_cpc` +0.066 [+0.014, +0.118]; - `full` +0.014 [-0.031, +0.059]; - `act_bm25_16k`
+0.031 [-0.010, +0.076]. **Finding.** At 16k the CPC context is level with the full trajectory; its lead over BM25
grows from +2.4 to +3.1 points but stays within noise on 288 questions. Spend about $3.
