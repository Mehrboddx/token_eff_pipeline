#!/bin/bash
# AMA-Bench budget sweep: act_cpc and act_bm25 at 16k (4k is the full run) on the local run's held-out sample
# (4 episodes per domain, seed 3; 288 questions), to see whether selection closes the gap to the full trajectory at
# a larger budget (TM in arXiv 2610.19474 beats long context at 26k) and whether CPC's edge over BM25 grows.
# GPU 1 only, after the Squeez queue; the compressor runs only for the CPC contexts. Gemini: about $3.
#
#   cp scripts/amabench_sweep.sh queue_out/ && nohup bash queue_out/amabench_sweep.sh > queue_out/amabench_sweep.log 2>&1 &
cd ~/token_eff_pipeline
export VERTEX_PROJECT=cs-poc-pjtbxc0qllmcraowi6w1wmi
L=logs_ama
while pgrep -f squeez_queue.sh >/dev/null || pgrep -f amabench_local.sh >/dev/null; do sleep 120; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy ($used MiB), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy, giving up"; exit 1; }

echo "$(date) starting the compressor on GPU 1"
GPU=1 bash scripts/cooperbench.sh server || { echo "$(date) FAIL compressor"; exit 1; }
docker run --rm --name amabench_sweep --network host --cpus 4 --user "$(id -u):$(id -g)" \
  -v "$PWD/$L:/app/$L" -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken \
  -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  --entrypoint python longmemeval-eval -m integrations.amabench.contexts --episodes $L/episodes.jsonl \
  --exclude $L/pilot_episodes.jsonl --per-domain 4 --seed 3 --conditions act_cpc,act_bm25 --budget 16000 \
  --suffix _16k --out $L/contexts_sweep.jsonl --workers 2 --url http://127.0.0.1:8765
status=$?
docker rm -f cpc-compress >/dev/null 2>&1
echo "$(date) compressor stopped; contexts exit $status"
rows=$(wc -l < $L/contexts_sweep.jsonl)
errors=$(grep -c '"error": "[^"]' $L/contexts_sweep.jsonl)
echo "$(date) contexts: $rows rows, $errors errors"
[ "$status" -eq 0 ] && [ "$errors" -eq 0 ] && [ "$rows" -le 600 ] || { echo "$(date) stopping before any API call"; exit 1; }

bash scripts/amabench.sh answer --contexts $L/contexts_sweep.jsonl --out $L/answers_sweep.jsonl \
  --conditions act_cpc_16k,act_bm25_16k || { echo "$(date) FAIL answer"; exit 1; }
bash scripts/amabench.sh judge --answers $L/answers_sweep.jsonl --out $L/judged_sweep.jsonl \
  || { echo "$(date) FAIL judge"; exit 1; }
bash scripts/amabench.sh score --contexts $L/contexts.jsonl,$L/contexts_act_bm25.jsonl,$L/contexts_sweep.jsonl \
  --judged $L/judged.jsonl,$L/judged_act_bm25.jsonl,$L/judged_sweep.jsonl \
  --conditions actions,act_bm25,act_cpc,act_bm25_16k,act_cpc_16k,full \
  --exclude-episodes $L/pilot_episodes.jsonl > $L/score_sweep.txt 2>&1
echo "$(date) SWEEP_DONE"
