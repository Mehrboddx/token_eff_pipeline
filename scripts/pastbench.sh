#!/bin/bash
# PAST-Bench task continuation with project memory (the paper's always_on_evaluation.tex, "Task continuation on
# PAST-Bench"; integrations/pastbench/run.py has the design). Acting model Qwen3.5-9B on GPU 1, no LLM judge, no API
# cost. Arms: none, full, bm25, cpcq (the CPC-trained Qwen3-Embedding-4B, ADAPTER), llm (9B-written memory), at
# 4,000 cl100k tokens of memory; plus bm25 and cpcq over a pool with every other family's sessions.
#   1. clone PAST-Bench at the pinned commit into third_party/PAST-Bench (once);
#   2. wait for the LME-V2 Medium run and for GPU 1 to be idle for 30 minutes (it is shared);
#   3. smoke: SM02_constraint_retention through every stage (logs_pastbench/smoke);
#   4. full: all 26 families (logs_pastbench/full): base, contexts, write, arms, summary.
#
#   setsid nohup bash queue_out/pastbench.sh > queue_out/pastbench.log 2>&1 < /dev/null &
cd ~/token_eff_pipeline
COMMIT=e0211224044e4ed48333a389ecd97e8545d93972
BASE="${BASE:-Qwen/Qwen3-Embedding-4B}"
ADAPTER="${ADAPTER:-logs_lmev2/budget/cpctrain/qwen3-emb-4b}"
mkdir -p logs_pastbench

pb() {  # pb <name> <stage> <out> <args...>
  name=$1; stage=$2; out=$3; shift 3
  docker run --rm --name "pastbench_$name" --gpus '"device=1"' --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_pastbench:/app/logs_pastbench" -v "$PWD/logs_lmev2/budget/cpctrain:/app/logs_lmev2/budget/cpctrain:ro" \
    -v "$PWD/third_party/PAST-Bench:/app/third_party/PAST-Bench" \
    -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OPENAI_API_KEY=unused \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m integrations.pastbench.run "$stage" --out "$out" \
    --pastbench /app/third_party/PAST-Bench --cpcq-base "$BASE" --cpcq-adapter "/app/$ADAPTER" --cpcq-cache /hf2 "$@"
}
errors() {  # errors <jsonl>: rows with an error
  n=$(grep -c '"error": "[^"]' "$1" 2>/dev/null || true); echo "${n:-0}"
}
stages() {  # stages <tag> <out> <args...>
  tag=$1; out=$2; shift 2
  for stage in base contexts write arms; do
    echo "$(date) $tag: $stage"
    pb "${tag}_$stage" "$stage" "$out" "$@" || { echo "$(date) FAIL $tag $stage"; exit 1; }
    for f in "$out/base.jsonl" "$out/runs.jsonl"; do
      [ -f "$f" ] || continue
      e=$(errors "$f"); total=$(wc -l < "$f")
      echo "$(date) $tag $stage: $f $total rows, $e with errors"
      [ "$e" -gt $((total / 10 + 1)) ] && { echo "$(date) $tag: too many errors"; grep '"error": "[^"]' "$f" | head -3; exit 1; }
    done
  done
  pb "${tag}_summary" summary "$out" "$@" > "$out/summary.txt.log" 2>&1
  cat "$out/summary.txt"
}

echo "$(date) 1. PAST-Bench at $COMMIT"
if [ ! -d third_party/PAST-Bench/.git ]; then
  git clone -q https://github.com/Gen-Verse/PAST-Bench.git third_party/PAST-Bench || { echo "$(date) FAIL clone"; exit 1; }
fi
git -C third_party/PAST-Bench checkout -q "$COMMIT" || { echo "$(date) FAIL checkout"; exit 1; }
[ -f "$ADAPTER/final/adapter_config.json" ] || { echo "$(date) no adapter in $ADAPTER"; exit 1; }

echo "$(date) 2. waiting for other jobs and for GPU 1"
while pgrep -f "lmev2_medium.sh|cpcagent4b.sh|cpcagentonly4b.sh|replay_cpcq4b.sh|replay_add_arm.sh" >/dev/null \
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

echo "$(date) 3. smoke: SM02_constraint_retention"
mkdir -p logs_pastbench/smoke
stages smoke logs_pastbench/smoke --families SM02_constraint_retention
echo "$(date) PASTBENCH_SMOKE_DONE"
[ "${STAGE:-all}" = smoke ] && exit 0

echo "$(date) 4. full: 26 families"
mkdir -p logs_pastbench/full
stages full logs_pastbench/full
echo "$(date) PASTBENCH_DONE"
