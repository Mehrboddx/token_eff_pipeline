#!/bin/bash
# CPC as a tool-output pruner on the Squeez test set (integrations/squeez/run.py). GPU 1 only, one job at a time:
# waits for the local Qwen run (amabench_local_*) to finish and GPU 1 to be idle, starts the compressor service,
# scores the 618 test examples, stops the service. No API calls.
#
#   cp scripts/squeez_queue.sh queue_out/ && nohup bash queue_out/squeez_queue.sh > queue_out/squeez.log 2>&1 &
cd ~/token_eff_pipeline
while docker ps --format '{{.Names}}' | grep -q '^amabench_local_'; do sleep 120; done
sleep 30
while docker ps --format '{{.Names}}' | grep -q '^amabench_local_'; do sleep 120; done  # between its stages
while pgrep -f amabench_sweep.sh >/dev/null; do sleep 120; done  # the 16k sweep holds the compressor
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy ($used MiB), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy, giving up"; exit 1; }

echo "$(date) starting the compressor on GPU 1"
GPU=1 bash scripts/cooperbench.sh server || { echo "$(date) FAIL compressor"; exit 1; }
mkdir -p logs_squeez third_party/squeez-hf  # a cache dir we own (~/.cache/huggingface/hub is not writable from the container)
squeez() {
  docker run --rm --name squeez_eval --network host --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_squeez:/app/logs_squeez" -v "$PWD/third_party/squeez-hf:/hf" -e HF_HOME=/hf -e HOME=/tmp \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    --entrypoint python longmemeval-eval -m integrations.squeez.run --url http://127.0.0.1:8765 "$@"
}
echo "$(date) smoke: 5 examples"
squeez --limit 5 --out logs_squeez/smoke && grep -q "errors 0$" logs_squeez/smoke/score_test.txt
status=$?
if [ "$status" -eq 0 ]; then
  echo "$(date) full: 618 examples"
  squeez --out logs_squeez
  status=$?
else
  echo "$(date) smoke failed"; cat logs_squeez/smoke/score_test.txt
fi
docker rm -f cpc-compress >/dev/null 2>&1
echo "$(date) compressor stopped; eval exit $status"
echo "$(date) SQUEEZ_DONE"
