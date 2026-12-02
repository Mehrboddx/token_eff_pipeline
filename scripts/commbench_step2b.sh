#!/bin/bash
# Follow-up to scripts/commbench_step2.sh: waits until that queue has finished, then runs the remaining sender arms
# with the same receiver setup (GPU 1 only, one job at a time, waits while GPU 1 is in use).
# rb_llm_gemini ran out of GPU memory in the first queue (unclosed thinking kept in the history; fixed in replay.py),
# and cpc_plain / random_handoff / bm25_handoff are rerun with the fix (they had 1-2 capped replies each).
#
#   cp scripts/commbench_step2b.sh queue_out/ && nohup bash queue_out/commbench_step2b.sh > queue_out/commbench_step2b.log 2>&1 &
cd ~/token_eff_pipeline
until grep -qE "ALL DONE|giving up" queue_out/commbench_step2.log 2>/dev/null; do sleep 120; done
OUT=logs/commbench/step2
MA=data/commbench/repobench/qwen-ma-9B-from-80B.jsonl

wait_gpu() {
  for _ in $(seq 1 72); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
    [ "$used" -lt 2000 ] && return 0
    echo "$(date) GPU1 busy ($used MiB), waiting before $1"
    sleep 300
  done
  echo "$(date) GPU1 still busy, giving up before $1"; exit 1
}

replay() {  # replay <tag> <messages file>
  tag=$1; msgs=$2
  [ -s "$msgs" ] || { echo "$(date) skip $tag: no $msgs"; return 0; }
  [ -s "$OUT/$tag.summary.json" ] && { echo "$(date) skip $tag: already done"; return 0; }
  wait_gpu "$tag"
  echo "$(date) start $tag"
  docker run --rm --name "commbench_$tag" --gpus '"device=1"' -v "$PWD/logs:/app/logs" \
    -v "$PWD/data/commbench:/app/data/commbench:ro" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -e HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python longmemeval-eval \
    -m integrations.commbench.replay --data "$MA" --out "$OUT/$tag.jsonl" --engine hf --online --messages "$msgs" \
    > "queue_out/commbench_$tag.out" 2>&1 || { echo "$(date) FAIL $tag"; tail -5 "queue_out/commbench_$tag.out"; return 1; }
  echo "$(date) done $tag $(tail -1 queue_out/commbench_$tag.out)"
}

replay rb_llm_gemini_stateless data/commbench/senders/repobench_llm_gemini_stateless.jsonl
replay rb_llm_gemini data/commbench/senders/repobench_llm_gemini.jsonl
# Hybrid sender (CPC + Provence + BM25), added after bm25_handoff beat cpc_handoff.
if [ ! -s "$OUT/msgs/hybrid_handoff.jsonl" ]; then
  wait_gpu hybrid_senders
  echo "$(date) start hybrid_senders"
  docker run --rm --name commbench_hybrid_senders --gpus '"device=1"' -v "$PWD/logs:/app/logs" \
    -v "$PWD/data/commbench:/app/data/commbench:ro" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -e HF_TOKEN --entrypoint python longmemeval-eval -m integrations.commbench.senders extractive \
    --rows "$OUT/repobench_rows.json" --arms hybrid_handoff --out-dir "$OUT/msgs" \
    > queue_out/commbench_hybrid_senders.out 2>&1 && echo "$(date) done hybrid_senders" || echo "$(date) FAIL hybrid_senders"
fi
replay rb_hybrid_handoff "$OUT/msgs/hybrid_handoff.jsonl"
replay rb_cpc_plain_v2 "$OUT/msgs/cpc_plain.jsonl"
replay rb_random_handoff_v2 "$OUT/msgs/random_handoff.jsonl"
replay rb_bm25_handoff_v2 "$OUT/msgs/bm25_handoff.jsonl"
echo "$(date) ALL DONE"
