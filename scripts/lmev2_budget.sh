#!/bin/bash
# Budget sweep on LongMemEval-V2 (integrations/lmev2/budget_sweep.py), GPU 1 only, one job at a time: is the
# answer in the excerpt of random, BM25, dense, CPC and Provence at budgets 4k-64k? No reader. Offline Hub.
#
#   OUT=logs_lmev2/budget setsid nohup bash queue_out/lmev2_budget.sh > queue_out/lmev2_budget.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/budget}"
BUDGETS="${BUDGETS:-4000,8000,16000,32000,64000}"
ARMS="${ARMS:-random,bm25,dense,cpc,provence}"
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

echo "$(date) budget sweep ($TIER, budgets $BUDGETS, arms $ARMS, out $OUT)"
lme budget yes integrations.lmev2.budget_sweep --units logs_lmev2/units --tier "$TIER" --out "$OUT/rows.jsonl" \
  --budgets "$BUDGETS" --arms "$ARMS" --domains "$DOMAINS" --limit "$LIMIT" || { echo "$(date) FAIL budget sweep"; exit 1; }
check "$OUT/rows.jsonl" "budget sweep"
lme summary no integrations.lmev2.budget_sweep --out "$OUT/rows.jsonl" --summary > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "$(date) BUDGET_DONE $OUT"
