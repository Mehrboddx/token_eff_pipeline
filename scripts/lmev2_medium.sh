#!/bin/bash
# LongMemEval-V2 Medium (the paper's always_on_evaluation.tex, "Retrieval scaling": repeat Small on Medium with the
# frozen budget): each question has its own haystack of 387-500 trajectories instead of Small's shared 100.
# BM25 against one CPC-trained 4B scorer (TAG/ADAPTER: the best on Small), GPU 1 only, one job at a time:
#   1. Medium units for every trajectory in a domain's haystacks (CPU; data.py --tier medium);
#   2. the budget sweep 4k-64k of bm25 and cpcq$TAG over each question's own haystack (logs_lmev2/medium/rows.jsonl);
#   3. the Qwen3.5-9B reader on both at 16k and 32k (the budgets read on Small), scored and paired per budget.
# STAGE=data stops after step 1. GPU 1 is shared: the GPU steps start after it has been idle for 30 minutes.
#
#   TAG=@4b ADAPTER=logs_lmev2/budget/cpctrain/qwen3-emb-4b \
#     setsid nohup bash queue_out/lmev2_medium.sh > queue_out/lmev2_medium.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/medium}"
BUDGETS="${BUDGETS:-4000,8000,16000,32000,64000}"
DOMAINS="${DOMAINS:-web,enterprise}"
BASE="${BASE:-Qwen/Qwen3-Embedding-4B}"
TAG="${TAG:-@4b}"
ADAPTER="${ADAPTER:-logs_lmev2/budget/cpctrain/qwen3-emb-4b}"
ROWS="$OUT/rows.jsonl"
ARMS="bm25,cpcq$TAG"
mkdir -p "$OUT"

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
check() {  # check <file> <step>
  n=$(grep -c '"error": "[^"]' "$1" 2>/dev/null || true); echo "$(date) $2 done, rows with errors: ${n:-0}"
  [ "${n:-0}" -eq 0 ] || { echo "$(date) $2 had errors, stopping"; grep '"error": "[^"]' "$1" | head -3; exit 1; }
}

echo "$(date) 1. Medium units"
if [ -s logs_lmev2/units/enterprise_medium.units.jsonl.gz ] && [ -s logs_lmev2/units/enterprise_medium.haystacks.json ]; then
  echo "$(date) reusing logs_lmev2/units/*_medium.*"
else
  lme medium_data no integrations.lmev2.data --data third_party/lmev2-data --tier medium --out logs_lmev2/units \
    || { echo "$(date) FAIL medium data"; exit 1; }
fi
ls -la logs_lmev2/units/
[ "${STAGE:-all}" = data ] && { echo "$(date) MEDIUM_DATA_DONE"; exit 0; }

while pgrep -f "cpcagent4b.sh|cpcagentonly4b.sh|replay_cpcq4b.sh|replay_add_arm.sh|cpcq4b_next.sh" >/dev/null \
    || docker ps --format '{{.Names}}' | grep -qE '^(cpc-compress|amabench_local_|squeez_eval|replay_|lmev2_)'; do sleep 120; done
idle=0
for _ in $(seq 1 576); do  # GPU 1 shared: idle (< 2 GB used) for 30 minutes straight, at most 48 hours
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
  if [ -n "$used" ] && [ "$used" -lt 2000 ]; then idle=$((idle + 1)); else idle=0; fi
  [ "$idle" -ge 6 ] && break
  [ "$idle" -eq 0 ] && echo "$(date) GPU1 in use (${used:-nvidia-smi failed} MiB), waiting"
  sleep 300
done
[ "$idle" -ge 6 ] || { echo "$(date) GPU1 not idle for 30 minutes within 48 hours, giving up"; exit 1; }

echo "$(date) 2. Medium budget sweep of $ARMS"
[ -f "$ADAPTER/final/adapter_config.json" ] || { echo "$(date) no adapter in $ADAPTER"; exit 1; }
ok=""
for attempt in 1 2; do
  lme medium_sweep yes integrations.lmev2.budget_sweep --units logs_lmev2/units --tier medium --out "$ROWS" \
    --budgets "$BUDGETS" --arms bm25,cpcq --domains "$DOMAINS" --tag "$TAG" --cpcq-base "$BASE" \
    --cpcq-adapter "$ADAPTER" --cpcq-cache /hf2 && { ok=1; break; }
  echo "$(date) sweep attempt $attempt failed"
done
[ -n "$ok" ] || { echo "$(date) FAIL sweep"; exit 1; }
check "$ROWS" "sweep"
lme summary no integrations.lmev2.budget_sweep --out "$ROWS" --summary > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"

echo "$(date) 3. reader at 16k, then 32k"
ANSWERS="$OUT/answers.jsonl"
for b in 16000 32000; do
  ok=""
  for attempt in 1 2; do
    lme medium_read yes integrations.lmev2.read --units logs_lmev2/units --tier medium --contexts "$ROWS" \
      --out "$ANSWERS" --budgets "$b" --arms "$ARMS" && { ok=1; break; }
    echo "$(date) read $b attempt $attempt failed"
  done
  [ -n "$ok" ] || { echo "$(date) FAIL read $b"; exit 1; }
  check "$ANSWERS" "read $b"
  lme score no integrations.lmev2.score --contexts "$ROWS" --answers "$ANSWERS" --by-budget > "$OUT/reader.txt" 2>&1
  cat "$OUT/reader.txt"
done
echo "$(date) MEDIUM_DONE"
