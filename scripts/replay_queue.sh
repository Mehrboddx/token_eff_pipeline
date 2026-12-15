#!/bin/bash
# Paired project-event replay (integrations/replay) on GPU 1 only, one job at a time. Waits until GPU 1 is idle,
# then: fixtures and the CPU arms (no GPU), the compressor service for cpc and cpc_fusion (then stopped), the
# embedding arm, the Qwen3.5-9B actor, the score. Every step stops the queue on errors. No API calls.
#
#   PAIRS=12 OUT=logs_replay/smoke bash scripts/replay_queue.sh        # smoke test
#   cp scripts/replay_queue.sh queue_out/ && PAIRS=300 OUT=logs_replay/full nohup bash queue_out/replay_queue.sh \
#       > queue_out/replay_full.log 2>&1 &
cd ~/token_eff_pipeline
PAIRS="${PAIRS:-12}"
OUT="${OUT:-logs_replay/smoke}"
SIZES="${SIZES:-3000,16000,64000}"
TOOL="${TOOL:-target}"  # target: the agent submits the target in effect, the CI system sets pass/fail (act.py)
CPC_PORT="${CPC_PORT:-18765}"  # 127.0.0.1:8765 is taken by another service on the server

while docker ps --format '{{.Names}}' | grep -qE '^(cpc-compress|amabench_local_|squeez_eval|replay_)'; do sleep 120; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy ($used MiB), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy, giving up"; exit 1; }

mkdir -p "$OUT" third_party/replay-hf  # an HF cache we own, for the embedding model
replay() {  # replay <name> <gpu: yes|no> <module> <args...>
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "replay_$name" "${flags[@]}" --network host --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_replay:/app/logs_replay" -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken -e DENSE_CACHE=/hf2 \
    -e HF_HOME=/hf -e HOME=/tmp -e HF_TOKEN -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
errors() { grep -c '"error": "[^"]' "$1" 2>/dev/null || true; }
check() {  # check <file> <step>
  n=$(errors "$1"); echo "$(date) $2 done, rows with errors: ${n:-0}"
  [ "${n:-0}" -eq 0 ] || { echo "$(date) $2 had errors, stopping"; grep '"error": "[^"]' "$1" | head -3; docker rm -f cpc-compress >/dev/null 2>&1; exit 1; }
}

echo "$(date) fixtures: $PAIRS pairs at $SIZES"
[ -s "$OUT/fixtures.jsonl" ] || replay gen no integrations.replay.generate --pairs "$PAIRS" --sizes "$SIZES" \
  --out "$OUT/fixtures.jsonl" || { echo "$(date) FAIL fixtures"; exit 1; }
replay cpu no integrations.replay.contexts --fixtures "$OUT/fixtures.jsonl" --out "$OUT/contexts.jsonl" \
  --arms event_only,recent,random,bm25,full || { echo "$(date) FAIL cpu arms"; exit 1; }
check "$OUT/contexts.jsonl" "cpu arms"

echo "$(date) starting the compressor on GPU 1"
GPU=1 CPC_PORT="$CPC_PORT" bash scripts/cooperbench.sh server || { echo "$(date) FAIL compressor"; exit 1; }
replay cpc no integrations.replay.contexts --fixtures "$OUT/fixtures.jsonl" --out "$OUT/contexts.jsonl" \
  --arms cpc,cpc_fusion --url "http://127.0.0.1:$CPC_PORT"
status=$?
docker rm -f cpc-compress >/dev/null 2>&1
echo "$(date) compressor stopped"
[ "$status" -eq 0 ] || { echo "$(date) FAIL cpc arms"; exit 1; }
check "$OUT/contexts.jsonl" "cpc arms"

replay dense yes integrations.replay.contexts --fixtures "$OUT/fixtures.jsonl" \
  --out "$OUT/contexts.jsonl" --arms dense || { echo "$(date) FAIL dense arm"; exit 1; }
check "$OUT/contexts.jsonl" "dense arm"

echo "$(date) actor: Qwen3.5-9B, tool $TOOL"
for attempt in 1 2 3; do  # the actor resumes from its output, so a crash costs only the reply in flight
  replay act yes integrations.replay.act --fixtures "$OUT/fixtures.jsonl" --contexts "$OUT/contexts.jsonl" \
    --out "$OUT/actions.jsonl" --tool "$TOOL" && break
  echo "$(date) actor attempt $attempt failed"
  [ "$attempt" -lt 3 ] || { echo "$(date) FAIL actor"; exit 1; }
  sleep 60
done
check "$OUT/actions.jsonl" "actor"

replay score no integrations.replay.score --fixtures "$OUT/fixtures.jsonl" --contexts "$OUT/contexts.jsonl" \
  --actions "$OUT/actions.jsonl" --out "$OUT/outcomes.jsonl" > "$OUT/score.txt" 2>&1
cat "$OUT/score.txt"
echo "$(date) REPLAY_DONE $OUT"
