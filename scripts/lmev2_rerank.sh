#!/bin/bash
# Provence re-rankers on LongMemEval-V2 (integrations/lmev2/rerank.py) added to a finished run, GPU 1 only, one
# job at a time: shared shortlists (BM25 + dense + CPC) and the provence, cpc_fusion and dense_fusion arms, the
# Qwen3.5-9B reader on those arms (appends to the run's answers), then the score of the whole run
# (score_rerank.txt; score.txt is kept). Offline Hub: every model is already in the caches (the shared one is read-only).
#
#   OUT=logs_lmev2/small setsid nohup bash queue_out/lmev2_rerank.sh > queue_out/lmev2_rerank.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/small}"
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

echo "$(date) shortlists and re-rankers ($TIER, out $OUT)"
lme rerank yes integrations.lmev2.rerank --units logs_lmev2/units --tier "$TIER" --out "$OUT/contexts.jsonl" \
  --limit "$LIMIT" || { echo "$(date) FAIL rerank"; exit 1; }
check "$OUT/contexts.jsonl" "rerank"
for attempt in 1 2 3; do  # the reader resumes from its output
  lme read yes integrations.lmev2.read --contexts "$OUT/contexts.jsonl" --out "$OUT/answers.jsonl" \
    --arms provence,cpc_fusion,dense_fusion && break
  echo "$(date) reader attempt $attempt failed"
  [ "$attempt" -lt 3 ] || { echo "$(date) FAIL reader"; exit 1; }
  sleep 60
done
check "$OUT/answers.jsonl" "reader"
lme score no integrations.lmev2.score --contexts "$OUT/contexts.jsonl" --answers "$OUT/answers.jsonl" \
  > "$OUT/score_rerank.txt" 2>&1
cat "$OUT/score_rerank.txt"
echo "$(date) RERANK_DONE $OUT"
