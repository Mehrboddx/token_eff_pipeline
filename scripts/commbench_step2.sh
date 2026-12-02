#!/bin/bash
# Step 2 of the Xie et al. replication (integrations/commbench): new senders into their receiver, RepoBench.
# Runs in the longmemeval-eval image on GPU 1 only, one job at a time; before each GPU job it waits (up to 6 h)
# until GPU 1 has less than 2 GB in use, so it never shares the card with someone else's job.
#
#   cp scripts/commbench_step2.sh queue_out/ && nohup bash queue_out/commbench_step2.sh > queue_out/commbench_step2.log 2>&1 &
cd ~/token_eff_pipeline
OUT=logs/commbench/step2
mkdir -p "$OUT/msgs" queue_out

wait_gpu() {
  for _ in $(seq 1 72); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
    [ "$used" -lt 2000 ] && return 0
    echo "$(date) GPU1 busy ($used MiB), waiting before $1"
    sleep 300
  done
  echo "$(date) GPU1 still busy, giving up before $1"; exit 1
}

run() {  # run <tag> <gpu:yes|no> <python args...>
  tag=$1; gpu=$2; shift 2
  [ "$gpu" = yes ] && wait_gpu "$tag"
  echo "$(date) start $tag"
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "commbench_$tag" "${flags[@]}" -v "$PWD/logs:/app/logs" \
    -v "$PWD/data/commbench:/app/data/commbench:ro" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
    -e HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python longmemeval-eval "$@" \
    > "queue_out/commbench_$tag.out" 2>&1 || { echo "$(date) FAIL $tag"; tail -5 "queue_out/commbench_$tag.out"; return 1; }
  echo "$(date) done $tag $(tail -1 queue_out/commbench_$tag.out)"
}

MA=data/commbench/repobench/qwen-ma-9B-from-80B.jsonl
RO=data/commbench/repobench/qwen-receiver-only.jsonl
replay() {  # replay <tag> <data> [--messages file]
  tag=$1; data=$2; shift 2
  run "$tag" yes -m integrations.commbench.replay --data "$data" --out "$OUT/$tag.jsonl" --engine hf --online "$@"
}

[ -s "$OUT/repobench_rows.json" ] || run rows no -m integrations.commbench.senders rows --out "$OUT/repobench_rows.json" || exit 1
[ -s "$OUT/msgs/cpc_handoff.jsonl" ] || run senders yes -m integrations.commbench.senders extractive \
  --rows "$OUT/repobench_rows.json" --out-dir "$OUT/msgs" || exit 1

replay rb_cpc_handoff "$MA" --messages "$OUT/msgs/cpc_handoff.jsonl"
replay rb_cpc_plain "$MA" --messages "$OUT/msgs/cpc_plain.jsonl"
replay rb_random_handoff "$MA" --messages "$OUT/msgs/random_handoff.jsonl"
LLM=data/commbench/senders/repobench_llm_gemini.jsonl
[ -s "$LLM" ] && replay rb_llm_gemini "$MA" --messages "$LLM"
replay rb_bm25_handoff "$MA" --messages "$OUT/msgs/bm25_handoff.jsonl"
replay rb_ro_online "$RO"
replay rb_ma80b_online "$MA"
echo "$(date) ALL DONE"
