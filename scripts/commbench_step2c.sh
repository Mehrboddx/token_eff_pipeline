#!/bin/bash
# Replaces the tail of commbench_step2b.sh: of the three reruns with the history fix, only random_handoff had steps
# after a capped reply (17); cpc_plain's capped reply was its last step and bm25_handoff had none, so their reruns
# would repeat identical inputs. Waits for the hybrid run to finish, then reruns random_handoff.
#
#   cp scripts/commbench_step2c.sh queue_out/ && nohup bash queue_out/commbench_step2c.sh > queue_out/commbench_step2c.log 2>&1 &
cd ~/token_eff_pipeline
while docker ps --format '{{.Names}}' | grep -q '^commbench_rb_hybrid_handoff$'; do sleep 60; done
echo "$(date) hybrid finished: $(tail -1 queue_out/commbench_rb_hybrid_handoff.out | cut -c1-200)"
OUT=logs/commbench/step2
MA=data/commbench/repobench/qwen-ma-9B-from-80B.jsonl
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy ($used MiB), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy, giving up"; exit 1; }
tag=rb_random_handoff_v2
echo "$(date) start $tag"
docker run --rm --name "commbench_$tag" --gpus '"device=1"' -v "$PWD/logs:/app/logs" \
  -v "$PWD/data/commbench:/app/data/commbench:ro" -v "$HOME/.cache/huggingface:/root/.cache/huggingface" \
  -e HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True --entrypoint python longmemeval-eval \
  -m integrations.commbench.replay --data "$MA" --out "$OUT/$tag.jsonl" --engine hf --online \
  --messages "$OUT/msgs/random_handoff.jsonl" > "queue_out/commbench_$tag.out" 2>&1 \
  && echo "$(date) done $tag $(tail -1 queue_out/commbench_$tag.out | cut -c1-200)" || echo "$(date) FAIL $tag"
echo "$(date) ALL DONE"
