#!/bin/bash
# Overnight chain, GPU 1 only, one job at a time:
#   1. CPC's training recipe on Qwen3-Embedding-0.6B (integrations/cpctrain): a 2-step smoke, then 132 steps;
#   2. the LongMemEval-V2 budget sweep (4k-64k, answer in the excerpt, no reader) for random, BM25, dense, CPC,
#      Provence, and - if training finished - the CPC-trained Qwen (cpcq) and its untrained control (cpcq0).
# A failed training run does not stop the sweep of the other arms.
#
#   setsid nohup bash queue_out/overnight_cpcq.sh > queue_out/overnight_cpcq.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/budget}"
BUDGETS="${BUDGETS:-4000,8000,16000,32000,64000}"
DOMAINS="${DOMAINS:-web,enterprise}"
TIER="${TIER:-small}"
LIMIT="${LIMIT:-0}"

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

TRAIN="$OUT/cpctrain/qwen3-emb-0.6b"
train() {  # train <out> <args...>: online (CQR is downloaded once into the experiment's own cache)
  o=$1; shift
  docker run --rm --name lmev2_cpctrain --gpus '"device=1"' --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/replay-hf:/hf2" -e HF_HOME=/hf2 -e HOME=/tmp \
    -e HF_TOKEN -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m integrations.cpctrain.train --cache /hf2 --out "$o" "$@"
}
ARMS="random,bm25,dense,cpc,provence"
echo "$(date) cpctrain smoke"
if [ -f "$TRAIN/final/adapter_config.json" ]; then
  echo "$(date) cpctrain already finished in $TRAIN, reusing it"; ARMS="$ARMS,cpcq0,cpcq"
elif train "$OUT/cpctrain/smoke" --steps 2 --accum 1 && echo "$(date) cpctrain full (132 steps)" && train "$TRAIN"; then
  ARMS="$ARMS,cpcq0,cpcq"
else
  echo "$(date) FAIL cpctrain: sweeping without cpcq"
fi
grep -h '"val_acc"' "$TRAIN/train_log.jsonl" 2>/dev/null

echo "$(date) budget sweep (budgets $BUDGETS, arms $ARMS, out $OUT)"
for attempt in 1 2; do
  lme budget yes integrations.lmev2.budget_sweep --units logs_lmev2/units --tier "$TIER" --out "$OUT/rows.jsonl" \
    --budgets "$BUDGETS" --arms "$ARMS" --domains "$DOMAINS" --limit "$LIMIT" \
    --cpcq-adapter "$TRAIN" --cpcq-cache /hf2 && break
  echo "$(date) sweep attempt $attempt failed"; [ "$attempt" -lt 2 ] || { echo "$(date) FAIL budget sweep"; break; }
done
lme summary no integrations.lmev2.budget_sweep --out "$OUT/rows.jsonl" --summary > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "$(date) OVERNIGHT_DONE $OUT"
