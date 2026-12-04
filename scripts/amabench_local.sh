#!/bin/bash
# AMA-Bench with Qwen3.5-9B in every role (integrations/amabench/local.py), on GPU 1 only, one job at a time.
# Waits until the evidence run has stopped the compressor and GPU 1 is idle, runs a one-episode smoke test (memory
# and speed at the 32k window), then the full sample: answers, judging, judge agreement, score.
#
#   cp scripts/amabench_local.sh queue_out/ && nohup bash queue_out/amabench_local.sh > queue_out/amabench_local.log 2>&1 &
cd ~/token_eff_pipeline
while docker ps --format '{{.Names}}' | grep -qx cpc-compress; do sleep 60; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy ($used MiB), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy, giving up"; exit 1; }

local_run() {  # local_run <name> <args...>
  name=$1; shift
  docker run --rm --name "amabench_local_$name" --gpus '"device=1"' --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_ama:/app/logs_ama" -v "$HOME/.cache/huggingface:/hf" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken \
    -e HF_HOME=/hf -e HOME=/tmp -e HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m integrations.amabench.local "$@"
}

echo "$(date) smoke: one held-out episode, every condition"
local_run smoke answer --exclude logs_ama/pilot_episodes.jsonl --per-domain 4 --seed 3 --max-episodes 1 \
  --out-dir logs_ama/local_smoke || { echo "$(date) FAIL smoke"; exit 1; }
errors=$(grep -c '"error": "[^"]' logs_ama/local_smoke/answers.jsonl logs_ama/local_smoke/messages.jsonl | awk -F: '{s+=$2} END {print s}')
echo "$(date) smoke done, rows with errors: $errors"
[ "$errors" -eq 0 ] || { echo "$(date) smoke had errors, stopping"; exit 1; }

echo "$(date) full: 24 held-out episodes (4 per domain), answers + judge + agreement"
local_run full all --exclude logs_ama/pilot_episodes.jsonl --per-domain 4 --seed 3 --out-dir logs_ama/local \
  || { echo "$(date) FAIL full"; exit 1; }
bash scripts/amabench.sh score --judged logs_ama/local/judged.jsonl --resamples 20000 > logs_ama/local/score.txt 2>&1
echo "$(date) ALL DONE"
