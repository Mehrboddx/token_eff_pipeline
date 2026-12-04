#!/bin/bash
# AMA-Bench held-out control: the action log + BM25-ranked observation lines (act_bm25), in the act_cpc layout and
# budget, so that act_cpc - act_bm25 compares the two rankings with everything else equal. Contexts on the CPU in the
# longmemeval-eval image (4 cores, no network, no GPU); reader and judge as in the full run (Gemini, about $4).
#
#   cp scripts/amabench_act_bm25.sh queue_out/ && nohup bash queue_out/amabench_act_bm25.sh > queue_out/amabench_act_bm25.log 2>&1 &
set -o pipefail
cd ~/token_eff_pipeline
export VERTEX_PROJECT=cs-poc-pjtbxc0qllmcraowi6w1wmi
L=logs_ama

echo "$(date) contexts: act_bm25 on the 160 held-out episodes"
docker run --rm --name amabench_act_bm25 --cpus 4 --network none --user "$(id -u):$(id -g)" \
  -v "$PWD/$L:/app/$L" -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken \
  -e HOME=/tmp -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
  --entrypoint python longmemeval-eval -m integrations.amabench.contexts --episodes $L/episodes.jsonl \
  --exclude $L/pilot_episodes.jsonl --conditions act_bm25 --out $L/contexts_act_bm25.jsonl --workers 1 --url none \
  || { echo "$(date) FAIL contexts"; exit 1; }
errors=$(grep -c '"error": "[^"]' $L/contexts_act_bm25.jsonl)
echo "$(date) contexts done: $(wc -l < $L/contexts_act_bm25.jsonl) rows, $errors errors"
[ "$errors" -eq 0 ] || { echo "$(date) context errors, stopping"; exit 1; }

echo "$(date) answer"
bash scripts/amabench.sh answer --contexts $L/contexts_act_bm25.jsonl --out $L/answers_act_bm25.jsonl --conditions act_bm25 \
  || { echo "$(date) FAIL answer"; exit 1; }
echo "$(date) judge"
bash scripts/amabench.sh judge --answers $L/answers_act_bm25.jsonl --out $L/judged_act_bm25.jsonl \
  || { echo "$(date) FAIL judge"; exit 1; }
bash scripts/amabench.sh score --contexts $L/contexts.jsonl,$L/contexts_act_bm25.jsonl \
  --judged $L/judged.jsonl,$L/judged_act_bm25.jsonl --conditions actions,bm25,act_random,act_bm25,act_cpc,full \
  --exclude-episodes $L/pilot_episodes.jsonl > $L/score_act_bm25.txt 2>&1
echo "$(date) ACT_BM25_DONE"
