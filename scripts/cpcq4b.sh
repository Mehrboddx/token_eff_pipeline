#!/bin/bash
# CPC's training recipe on Qwen3-Embedding-4B (the 0.6B run: overnight_cpcq.sh), GPU 1 only, one job at a time:
#   1. a 2-step training smoke at micro-batch 4 (falls back to 2; accumulation keeps 32 examples per step - fewer
#      in-batch negatives than the recipe's micro-batch 8, which does not fit a 4B base on 24 GB at 6144 tokens);
#   2. the LongMemEval-V2 budget sweep of plain dense retrieval with the 4B base (dense@4b);
#   3. 132 training steps, then the sweep of the trained (cpcq@4b) and untrained (cpcq0@4b) CPC scorer.
# Rows are appended to the 0.6B sweep's rows.jsonl (backed up as rows_0.6b.jsonl), summary in summary4b.txt.
#
#   setsid nohup bash queue_out/cpcq4b.sh > queue_out/cpcq4b.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/budget}"
BUDGETS="${BUDGETS:-4000,8000,16000,32000,64000}"
DOMAINS="${DOMAINS:-web,enterprise}"
TIER="${TIER:-small}"
LIMIT="${LIMIT:-0}"
BASE="${BASE:-Qwen/Qwen3-Embedding-4B}"
TAG="${TAG:-@4b}"

while pgrep -f "replay_queue.sh|replay_add_arm.sh|lmev2_queue.sh" >/dev/null \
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

TRAIN="$OUT/cpctrain/qwen3-emb-4b"
train() {  # train <out> <args...>: online (CQR is downloaded once into the experiment's own cache)
  o=$1; shift
  docker run --rm --name lmev2_cpctrain --gpus '"device=1"' --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/replay-hf:/hf2" -e HF_HOME=/hf2 -e HOME=/tmp \
    -e HF_TOKEN -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m integrations.cpctrain.train --cache /hf2 --out "$o" "$@"
}

# the 0.6B rows stay as they were; the new rows are appended under the tagged names
[ -f "$OUT/rows_0.6b.jsonl" ] || cp "$OUT/rows.jsonl" "$OUT/rows_0.6b.jsonl"
sweep() {  # sweep <arm>: one 4B model on the GPU at a time
  for attempt in 1 2; do
    lme budget yes integrations.lmev2.budget_sweep --units logs_lmev2/units --tier "$TIER" --out "$OUT/rows.jsonl" \
      --budgets "$BUDGETS" --arms "$1" --domains "$DOMAINS" --limit "$LIMIT" --tag "$TAG" \
      --dense-base "$BASE" --cpcq-base "$BASE" --cpcq-adapter "$TRAIN" --cpcq-cache /hf2 && return 0
    echo "$(date) sweep $1 attempt $attempt failed"
  done
  echo "$(date) FAIL sweep $1"; return 1
}

MICRO=""
for m in 4 2; do
  echo "$(date) cpctrain smoke, $BASE, micro-batch $m"
  if train "$OUT/cpctrain/smoke4b" --base "$BASE" --steps 2 --micro "$m" --accum 1; then MICRO=$m; break; fi
done
[ -n "$MICRO" ] || { echo "$(date) FAIL cpctrain smoke"; exit 1; }

echo "$(date) dense sweep, $BASE"
sweep dense

if [ -f "$TRAIN/final/adapter_config.json" ]; then
  echo "$(date) cpctrain already finished in $TRAIN, reusing it"
else
  echo "$(date) cpctrain full (132 steps, micro $MICRO x accum $((32 / MICRO)))"
  train "$TRAIN" --base "$BASE" --micro "$MICRO" --accum $((32 / MICRO)) || { echo "$(date) FAIL cpctrain"; exit 1; }
fi
grep -h '"val_acc"' "$TRAIN/train_log.jsonl"
sweep cpcq && sweep cpcq0

lme summary no integrations.lmev2.budget_sweep --out "$OUT/rows.jsonl" --summary \
  --pairs "cpcq$TAG:dense$TAG,cpcq$TAG:cpcq0$TAG,cpcq$TAG:cpcq,cpcq$TAG:cpc,dense$TAG:dense,cpcq$TAG:provence" \
  > "$OUT/summary4b.txt" 2>&1
cat "$OUT/summary4b.txt"
echo "$(date) CPCQ4B_DONE $OUT"
