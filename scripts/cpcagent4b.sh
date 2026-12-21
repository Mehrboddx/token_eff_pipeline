#!/bin/bash
# CPC's recipe on Qwen3-Embedding-4B with agent data: half CQR (as cpcq@4b), half next-decision examples from
# coding-agent runs (integrations/cpctrain/agentic.py, nebius/SWE-agent-trajectories). Then the same tests as
# cpcq@4b, against bm25 and cpcq@4b only. GPU 1 only, one job at a time; GPU 1 is shared, so the GPU steps start
# only after it has been idle for 30 minutes straight (the data step runs on the CPU at once):
#   1. build the agent examples (CPU; all 12 shards, 2 runs per issue, 4224 train rows kept, as many as CQR has);
#   2. a 2-step training smoke, then 264 steps (one pass over CQR + agent rows, micro 2 x accum 16 as cpcq@4b);
#   3. the LongMemEval-V2 budget sweep of the new scorer (cpcq@4bagent) beside bm25 and cpcq@4b (kept4b.jsonl);
#   4. the Qwen3.5-9B reader on it at 16k and 32k (answers4b.jsonl), paired with bm25 and cpcq@4b;
#   5. the project-event replay (arm cpcqagent) at 16k and 64k through replay_cpcq4b.sh.
#
# AGENT_ONLY=1 NAME=agentonly TAG=@4bagentonly STEPS=132: agent rows only, no CQR (one pass over the 4224 rows,
# as many steps as cpcq@4b had on CQR); rows cpcq@4bagentonly, replay arm cpcqagentonly.
#
#   cp scripts/cpcagent4b.sh queue_out/ && setsid nohup bash queue_out/cpcagent4b.sh > queue_out/cpcagent4b.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/budget}"
BUDGETS="${BUDGETS:-4000,8000,16000,32000,64000}"
DOMAINS="${DOMAINS:-web,enterprise}"
BASE="${BASE:-Qwen/Qwen3-Embedding-4B}"
TAG="${TAG:-@4bagent}"
STEPS="${STEPS:-264}"
NAME="${NAME:-agent}"            # agentonly: AGENT_ONLY=1 NAME=agentonly TAG=@4bagentonly STEPS=132
TRAIN_FLAGS=()
[ "${AGENT_ONLY:-0}" = 1 ] && TRAIN_FLAGS=(--no-cqr)
DATA="$OUT/cpctrain/agentic.jsonl"
TRAIN="$OUT/cpctrain/qwen3-emb-4b-$NAME"
ROWS="$OUT/kept4b.jsonl"

while pgrep -f "replay_queue.sh|replay_add_arm.sh|lmev2_queue.sh|cpcq4b.sh|cpcq4b_next.sh|replay_cpcq4b.sh" >/dev/null \
    || docker ps --format '{{.Names}}' | grep -qE '^(cpc-compress|amabench_local_|squeez_eval|replay_|lmev2_)'; do sleep 120; done
wait_gpu() {  # GPU 1 shared with others: start only after it has been idle (< 2 GB used) for 30 minutes straight
  idle=0
  for _ in $(seq 1 576); do  # at most 48 hours
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
    if [ -n "$used" ] && [ "$used" -lt 2000 ]; then idle=$((idle + 1)); else idle=0; fi
    [ "$idle" -ge 6 ] && { echo "$(date) GPU1 idle for 30 minutes, starting"; return 0; }
    [ "$idle" -eq 0 ] && echo "$(date) GPU1 in use (${used:-nvidia-smi failed} MiB), waiting"
    sleep 300
  done
  echo "$(date) GPU1 not idle for 30 minutes within 48 hours, giving up"; return 1
}

lme() {  # lme <name> <gpu: yes|no> <module> <args...>
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "lmev2_$name" "${flags[@]}" --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/lmev2:/app/third_party/lmev2:ro" \
    -v "$PWD/third_party/lmev2-data:/app/third_party/lmev2-data:ro" \
    -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken -e DENSE_CACHE=/hf2 \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e HOME=/tmp -e HF_TOKEN -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
online() {  # online <name> <gpu: yes|no> <module> <args...>: downloads go into the experiment's own cache (/hf2)
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "lmev2_$name" "${flags[@]}" --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/replay-hf:/hf2" -e HF_HOME=/hf2 -e HOME=/tmp \
    -e HF_TOKEN -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e USE_HUB_KERNELS=NO \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
check() {  # check <file> <step>
  n=$(grep -c '"error": "[^"]' "$1" 2>/dev/null || true); echo "$(date) $2 done, rows with errors: ${n:-0}"
  [ "${n:-0}" -eq 0 ] || { echo "$(date) $2 had errors, stopping"; grep '"error": "[^"]' "$1" | head -3; exit 1; }
}

echo "$(date) 1. agent examples"
if [ -s "$DATA" ]; then
  echo "$(date) reusing $DATA"
else
  online agentic no integrations.cpctrain.agentic --cache /hf2 --shards 0,1,2,3,4,5,6,7,8,9,10,11 --max-examples 4224 \
    --out "$DATA" || { echo "$(date) FAIL agentic data"; exit 1; }
fi

wait_gpu || exit 1
echo "$(date) 2. training smoke, then $STEPS steps"
online cpctrain yes integrations.cpctrain.train --cache /hf2 --out "$OUT/cpctrain/smoke4b$NAME" --base "$BASE" \
  --extra "$DATA" "${TRAIN_FLAGS[@]}" --extra-val 16 --steps 2 --micro 2 --accum 1 || { echo "$(date) FAIL training smoke"; exit 1; }
if [ -f "$TRAIN/final/adapter_config.json" ]; then
  echo "$(date) training already finished in $TRAIN, reusing it"
else
  online cpctrain yes integrations.cpctrain.train --cache /hf2 --out "$TRAIN" --base "$BASE" --extra "$DATA" "${TRAIN_FLAGS[@]}" \
    --steps "$STEPS" --micro 2 --accum 16 || { echo "$(date) FAIL training"; exit 1; }
fi
grep -h '"val_acc"' "$TRAIN/train_log.jsonl"

echo "$(date) 3. budget sweep of cpcq$TAG"
[ -f "$OUT/kept4b_before_$NAME.jsonl" ] || cp "$ROWS" "$OUT/kept4b_before_$NAME.jsonl"
ok=""
for attempt in 1 2; do
  lme budget yes integrations.lmev2.budget_sweep --units logs_lmev2/units --out "$ROWS" --budgets "$BUDGETS" \
    --arms cpcq --domains "$DOMAINS" --tag "$TAG" --cpcq-base "$BASE" --cpcq-adapter "$TRAIN" --cpcq-cache /hf2 \
    && { ok=1; break; }
  echo "$(date) sweep attempt $attempt failed"
done
[ -n "$ok" ] || { echo "$(date) FAIL sweep"; exit 1; }
check "$ROWS" "sweep"
lme summary no integrations.lmev2.budget_sweep --out "$ROWS" --summary --pairs "cpcq$TAG:cpcq@4b" \
  > "$OUT/summary_${NAME}4b.txt" 2>&1
cat "$OUT/summary_${NAME}4b.txt"

echo "$(date) 4. reader at 16k, then 32k"
ANSWERS="$OUT/answers4b.jsonl"
for b in 16000 32000; do
  ok=""
  for attempt in 1 2; do
    lme read yes integrations.lmev2.read --units logs_lmev2/units --contexts "$ROWS" --out "$ANSWERS" \
      --budgets "$b" --arms "cpcq$TAG" && { ok=1; break; }
    echo "$(date) read $b attempt $attempt failed"
  done
  [ -n "$ok" ] || { echo "$(date) FAIL read $b"; exit 1; }
  check "$ANSWERS" "read $b"
  lme score no integrations.lmev2.score --contexts "$ROWS" --answers "$ANSWERS" --by-budget \
    --pairs "cpcq$TAG:cpcq@4b" > "$OUT/reader_${NAME}4b.txt" 2>&1
  cat "$OUT/reader_${NAME}4b.txt"
done
echo "$(date) LMEV2_${NAME}4B_DONE"

echo "$(date) 5. replay"
REPLAY_ARM="cpcq$NAME" ADAPTER="$PWD/$TRAIN" bash scripts/replay_cpcq4b.sh || { echo "$(date) FAIL replay"; exit 1; }
echo "$(date) CPC${NAME}4B_DONE"
