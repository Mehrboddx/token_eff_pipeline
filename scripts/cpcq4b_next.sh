#!/bin/bash
# After cpcq4b.sh (the CPC recipe on Qwen3-Embedding-4B), GPU 1 only, one job at a time:
#   1. smoke: --limit 2 per domain, a Provence-on-BM25 arm, and the reader on its 4k rows (4 answers);
#   2. the budget sweep again with the excerpts' unit ids kept (kept4b.jsonl): bm25, dense@4b, cpcq@4b, and
#      Provence on three shortlists (bm25+dense@4b, bm25+cpcq@4b, bm25+dense@4b+cpcq@4b): does the trained
#      ranker give Provence a better shortlist, and does it replace dense there?
#   3. the Qwen3.5-9B reader on bm25, dense@4b, cpcq@4b and Provence on the three-ranker shortlist (chosen before
#      the run), at 16k and then 32k memory tokens: does the answer-in-excerpt gain carry to answers?
#   4. a second training seed (--seed 1, data order and dropout) and its sweep (cpcq@4b-s1): is the gain over
#      dense@4b the recipe's or one run's?
#
#   setsid nohup bash queue_out/cpcq4b_next.sh > queue_out/cpcq4b_next.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/budget}"
BUDGETS="${BUDGETS:-4000,8000,16000,32000,64000}"
DOMAINS="${DOMAINS:-web,enterprise}"
BASE="${BASE:-Qwen/Qwen3-Embedding-4B}"
TAG="${TAG:-@4b}"
TRAIN="$OUT/cpctrain/qwen3-emb-4b"
TRAIN1="$OUT/cpctrain/qwen3-emb-4b-s1"
ROWS="$OUT/kept4b.jsonl"
PROVENCE="provence-bm25+dense$TAG+cpcq$TAG"
READ_ARMS="bm25,dense$TAG,cpcq$TAG,$PROVENCE"

while pgrep -f "replay_queue.sh|replay_add_arm.sh|lmev2_queue.sh|cpcq4b.sh" >/dev/null \
    || docker ps --format '{{.Names}}' | grep -qE '^(cpc-compress|amabench_local_|squeez_eval|replay_|lmev2_)'; do sleep 120; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ -n "$used" ] && [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy or unavailable (${used:-nvidia-smi failed}), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ -n "$used" ] && [ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy or unavailable, giving up"; exit 1; }

lme() {  # lme <name> <gpu: yes|no> <module> <args...>
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "lmev2_$name" "${flags[@]}" --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/lmev2:/app/third_party/lmev2:ro" \
    -v "$PWD/third_party/lmev2-data:/app/third_party/lmev2-data:ro" \
    -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken -e DENSE_CACHE=/hf2 \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e HOME=/tmp -e HF_TOKEN -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
check() {  # check <file> <step>
  n=$(grep -c '"error": "[^"]' "$1" 2>/dev/null || true); echo "$(date) $2 done, rows with errors: ${n:-0}"
  [ "${n:-0}" -eq 0 ] || { echo "$(date) $2 had errors, stopping"; grep '"error": "[^"]' "$1" | head -3; exit 1; }
}
sweep() {  # sweep <rows> <tag> <adapter> <arms> [args...]: retried once (finished rows are kept)
  rows=$1; tag=$2; adapter=$3; arms=$4; shift 4
  for attempt in 1 2; do
    lme budget yes integrations.lmev2.budget_sweep --units logs_lmev2/units --out "$rows" --budgets "$BUDGETS" \
      --arms "$arms" --domains "$DOMAINS" --tag "$tag" --dense-base "$BASE" --cpcq-base "$BASE" \
      --cpcq-adapter "$adapter" --cpcq-cache /hf2 "$@" && return 0
    echo "$(date) sweep $arms attempt $attempt failed"
  done
  echo "$(date) FAIL sweep $arms"; return 1
}
read_at() {  # read_at <rows> <answers> <budget> <arms>
  for attempt in 1 2; do
    lme read yes integrations.lmev2.read --units logs_lmev2/units --contexts "$1" --out "$2" --budgets "$3" \
      --arms "$4" && return 0
    echo "$(date) read $3 attempt $attempt failed"
  done
  echo "$(date) FAIL read $3"; return 1
}

echo "$(date) 1. smoke"
SMOKE="$OUT/smoke_next"
mkdir -p "$SMOKE"
sweep "$SMOKE/rows.jsonl" "$TAG" "$TRAIN" random,bm25,provence-bm25 --limit 2 || exit 1
check "$SMOKE/rows.jsonl" "smoke sweep"
read_at "$SMOKE/rows.jsonl" "$SMOKE/answers.jsonl" 4000 bm25,provence-bm25 || exit 1
check "$SMOKE/answers.jsonl" "smoke read"
lme score no integrations.lmev2.score --contexts "$SMOKE/rows.jsonl" --answers "$SMOKE/answers.jsonl" --by-budget \
  --resamples 200 | head -12

echo "$(date) 2. sweep with kept units and three Provence shortlists"
sweep "$ROWS" "$TAG" "$TRAIN" "bm25,dense,cpcq,provence-bm25+dense,provence-bm25+cpcq,provence-bm25+dense+cpcq" || exit 1
check "$ROWS" "sweep"
PAIRS="cpcq$TAG:dense$TAG,$PROVENCE:provence-bm25+dense$TAG,provence-bm25+cpcq$TAG:provence-bm25+dense$TAG"
PAIRS="$PAIRS,$PROVENCE:cpcq$TAG,$PROVENCE:provence"
lme summary no integrations.lmev2.budget_sweep --out "$OUT/rows.jsonl,$ROWS" --summary --pairs "$PAIRS" \
  > "$OUT/summary_kept4b.txt" 2>&1
cat "$OUT/summary_kept4b.txt"

echo "$(date) 3. reader at 16k, then 32k"
ANSWERS="$OUT/answers4b.jsonl"
for b in 16000 32000; do
  read_at "$ROWS" "$ANSWERS" "$b" "$READ_ARMS" || exit 1
  check "$ANSWERS" "read $b"
  lme score no integrations.lmev2.score --contexts "$ROWS" --answers "$ANSWERS" --by-budget \
    --pairs "cpcq$TAG:dense$TAG,$PROVENCE:cpcq$TAG,$PROVENCE:dense$TAG" > "$OUT/reader4b.txt" 2>&1
  cat "$OUT/reader4b.txt"
done
echo "$(date) READER4B_DONE"

echo "$(date) 4. second training seed"
if [ -f "$TRAIN1/final/adapter_config.json" ]; then
  echo "$(date) seed 1 already trained in $TRAIN1, reusing it"
else
  docker run --rm --name lmev2_cpctrain --gpus '"device=1"' --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/replay-hf:/hf2" -e HF_HOME=/hf2 -e HOME=/tmp \
    -e HF_TOKEN -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m integrations.cpctrain.train --cache /hf2 --out "$TRAIN1" \
    --base "$BASE" --micro 2 --accum 16 --seed 1 || { echo "$(date) FAIL cpctrain seed 1"; exit 1; }
fi
grep -h '"val_acc"' "$TRAIN1/train_log.jsonl"
sweep "$ROWS" "$TAG-s1" "$TRAIN1" cpcq || exit 1
check "$ROWS" "sweep seed 1"
lme summary no integrations.lmev2.budget_sweep --out "$OUT/rows.jsonl,$ROWS" --summary \
  --pairs "$PAIRS,cpcq$TAG-s1:dense$TAG,cpcq$TAG-s1:cpcq$TAG" > "$OUT/summary_kept4b.txt" 2>&1
cat "$OUT/summary_kept4b.txt"
echo "$(date) CPCQ4B_NEXT_DONE"
