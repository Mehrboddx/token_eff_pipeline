#!/bin/bash
# Add one service-ranked arm (e.g. provence) to a finished replay run on GPU 1, one job at a time: the arm's
# contexts from the compressor service (then stopped), the Qwen3.5-9B actor on those rows only (it appends to
# the run's actions and resumes), and the score of the whole run again (score_<ARM>.txt; score.txt is kept).
#
#   ARM=provence SIZES=16000,64000 OUT=logs_replay/full bash scripts/replay_add_arm.sh
cd ~/token_eff_pipeline
ARM="${ARM:-provence}"
SIZES="${SIZES:-16000,64000}"
OUT="${OUT:-logs_replay/full}"
TOOL="${TOOL:-target}"
CPC_PORT="${CPC_PORT:-18765}"  # 127.0.0.1:8765 is taken by another service on the server

[ -s "$OUT/fixtures.jsonl" ] || { echo "no fixtures in $OUT"; exit 1; }
while docker ps --format '{{.Names}}' | grep -qE '^(cpc-compress|amabench_local_|squeez_eval|replay_|lmev2_)'; do sleep 120; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
[ -n "$used" ] && [ "$used" -lt 2000 ] || { echo "$(date) GPU1 busy or unavailable (${used:-nvidia-smi failed})"; exit 1; }

replay() {  # replay <name> <gpu: yes|no> <module> <args...>
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "replay_$name" "${flags[@]}" --network host --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_replay:/app/logs_replay" -v "$HOME/.cache/huggingface:/hf" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e HOME=/tmp -e PYTHONUNBUFFERED=1 -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
errors() { grep -c '"error": "[^"]' "$1" 2>/dev/null || true; }

echo "$(date) $ARM at $SIZES: starting the compressor on GPU 1"
GPU=1 CPC_PORT="$CPC_PORT" bash scripts/cooperbench.sh server || { echo "$(date) FAIL compressor"; exit 1; }
replay "ctx_$ARM" no integrations.replay.contexts --fixtures "$OUT/fixtures.jsonl" --out "$OUT/contexts.jsonl" \
  --arms "$ARM" --sizes "$SIZES" --url "http://127.0.0.1:$CPC_PORT"
status=$?
docker rm -f cpc-compress >/dev/null 2>&1
echo "$(date) compressor stopped"
[ "$status" -eq 0 ] || { echo "$(date) FAIL contexts"; exit 1; }
echo "$(date) contexts rows with errors: $(errors "$OUT/contexts.jsonl")"

for attempt in 1 2 3; do  # the actor resumes from its output
  replay "act_$ARM" yes integrations.replay.act --fixtures "$OUT/fixtures.jsonl" --contexts "$OUT/contexts.jsonl" \
    --out "$OUT/actions.jsonl" --arms "$ARM" --sizes "$SIZES" --tool "$TOOL" && break
  echo "$(date) actor attempt $attempt failed"
  [ "$attempt" -lt 3 ] || { echo "$(date) FAIL actor"; exit 1; }
  sleep 60
done
echo "$(date) actions rows with errors: $(errors "$OUT/actions.jsonl")"

replay score no integrations.replay.score --fixtures "$OUT/fixtures.jsonl" --contexts "$OUT/contexts.jsonl" \
  --actions "$OUT/actions.jsonl" --out "$OUT/outcomes.jsonl" > "$OUT/score_$ARM.txt" 2>&1
cat "$OUT/score_$ARM.txt"
echo "$(date) ADD_ARM_DONE $ARM"
