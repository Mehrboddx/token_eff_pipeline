# Pre-registration: the LongMemEval-tuned CPC-Mem pipeline on LoCoMo

Written 2026-11-30, before any LoCoMo result of this pipeline exists.

## Why

On LongMemEval-S the pipeline below scored 90.0 against 85.0 for the paper's best (fusion 1k)
and 84.2 for fusion 4k (plain reader). It was designed after reading failures on those same 500
questions, so that number is in-sample. LoCoMo was not used for any of its choices. This run tests
whether the gain carries over to data the design never saw.

## The frozen pipeline (no setting changes after this commit)

1. Units, layout, recent turns (4), sentence threshold (20), min unit words (4): as in the paper.
2. CPC-Mistral-7B (bidirectional, 6,144-token session chunks) + Provence z-score fusion, W = 0.25.
3. UPR re-ranking: Qwen/Qwen2.5-1.5B-Instruct scores mean log p(question | unit) for the top 300
   units by fused score (`analysis/upr_scores.py`, prompt unchanged); each of those units gets
   + 0.5 * z(UPR) (`analysis/upr_render.py`, gamma 0.5).
4. Greedy selection to 1,000 cl100k tokens, rendered as in the paper.
5. Gemini 2.5 Flash, temperature 0, `--reader memory` (prompt unchanged).
6. The answer and question go to the FOUND/MISSING classifier (`analysis/escalate.classify`,
   prompt unchanged). On MISSING, the final answer is the one from the fusion 4k context (run 0054),
   answered with the same reader and temperature.
7. LLM judge as in the paper.

The memory reader and UPR prompts speak of "a user" and "an AI assistant"; LoCoMo conversations are
between two people. They are kept unchanged on purpose: adapting them would be tuning on LoCoMo.

## Primary hypothesis and test

H1: the frozen pipeline is more accurate than fusion 4k with the plain reader at temperature 0
(run 0054, 82.1%, the paper's best LoCoMo result), on all 1,540 non-adversarial questions.
Test: exact two-sided McNemar on paired correctness, alpha = 0.05. The result is reported whatever
it is.

## Secondary (descriptive, not headline)

- S1: memory reader vs plain reader on the same fusion 4k contexts (McNemar).
- S2: evidence recall at 1k, fusion vs fusion + UPR (no answers needed).
- S3: mean memory tokens of the pipeline vs fusion 4k; share of questions escalated.
- Full history (81.6) was answered with sampling, not temperature 0; it is quoted, not tested.

## Rules

- No exclusions. API errors are retried until none remain.
- A bug that crashes a step may be fixed only if it does not change selection, prompts or budgets;
  any such fix is listed below.
- Budget: about $9 of Gemini (1k and 4k answers, judges, classifier); hard stop at $12.

## Deviations

None in the pipeline. Bookkeeping only: the UPR 1k contexts are run 0099
(`logs/eval_longmemeval_run0099_compress_locomo_cpc-mistral_b1000_fuse0.25_upr.jsonl`), and run 0100 is the same
render with gamma 0 (plain fusion 1k), used for S2 only. UPR ran with batch 32, as on LongMemEval (batch does not
change scores). No API errors remained in any answer log.

## Result (2026-11-30)

**H1 is not supported. The pipeline is significantly worse than its baseline on LoCoMo.**

| arm (Gemini 2.5 Flash, t0) | accuracy | mean tokens |
|---|---|---|
| fusion 4k, plain reader (run 0054, baseline) | 82.1 | 4,002 |
| fusion 4k, memory reader | 83.2 | 4,002 |
| fusion + UPR 1k, memory reader | 78.2 | 999 |
| **frozen pipeline (1k -> 4k on MISSING)** | **79.5** | 1,331 |

- H1: pipeline vs baseline, 61 better / 101 worse, exact McNemar p = 0.0021 (in the wrong direction).
- S1: memory vs plain reader at 4k, 73 / 56, p = 0.16 (+1.1; temporal +4.4).
- S2: evidence-turn recall at 1k, fusion 93.2 vs + UPR 92.6 (-0.6, 95% CI over the 10 conversations
  [-1.35, +0.12]); all evidence kept 87.8 vs 86.7; UPR better on 24 questions, worse on 52.
- S3: 8.3% escalated (128/1,540); the pipeline uses 1,331 tokens, a third of fusion 4k.

By type (plain 4k / pipeline): multi-hop 67.0 / 59.2, open-domain 68.8 / 67.7, single-hop 90.8 / 87.8,
temporal 76.3 / 79.1.

Reading: the classifier answered FOUND for 1,412 questions, but only 81.9% of those were right, so the cascade
escalates too few of the 1k misses (on MISSING, 1k is right 38.3% vs 4k 53.1%). UPR, which held out at +2.7 recall
on LongMemEval, does not help retrieval here. The LongMemEval gain of the pipeline does not generalise; the memory
reader is the only part that points the same way on both datasets, and on LoCoMo it is not significant.
