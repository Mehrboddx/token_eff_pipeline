#!/bin/bash
# LongMemEval-S (500 questions) at a 4k budget with the CPC-trained Qwen3-Embedding-4B (cpcq@4b, adapter from
# scripts/cpcq4b.sh, no new training) in place of CPC-Mistral. GPU part only (--stage compress, no Gemini): every
# setting is run 0001's (CPC-Mistral 4k: limit 500, seed 42, sentence threshold 20, recent turns 4, min unit words 4,
# sequence length 6144, bidirectional attention, default selection); only the encoder differs. The compress log
# carries evidence recall per question; the answers (Gemini) are a later --stage answer on it.
# First a 5-question smoke (logs_lmes_smoke), then the full run (logs_lmes, its own score cache). Waits for GPU 1 to be
# idle (< 2 GB) for 30 minutes straight, since it is shared.
#
#   cp scripts/lmes_cpcq4b.sh queue_out/ && setsid nohup bash queue_out/lmes_cpcq4b.sh > queue_out/lmes_cpcq4b.log 2>&1 &
cd ~/token_eff_pipeline
ADAPTERS="$PWD/logs_lmev2/budget/cpctrain"
[ -f "$ADAPTERS/qwen3-emb-4b/final/adapter_config.json" ] || { echo "$(date) FAIL no adapter in $ADAPTERS/qwen3-emb-4b"; exit 1; }

wait_gpu() {  # GPU 1 shared: idle (< 2 GB used) for 30 minutes straight, at most 48 hours
  idle=0
  for _ in $(seq 1 576); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
    if [ -n "$used" ] && [ "$used" -lt 2000 ]; then idle=$((idle + 1)); else idle=0; fi
    [ "$idle" -ge 6 ] && { echo "$(date) GPU1 idle for 30 minutes, starting"; return 0; }
    [ "$idle" -eq 0 ] && echo "$(date) GPU1 in use (${used:-nvidia-smi failed} MiB), waiting"
    sleep 300
  done
  echo "$(date) FAIL GPU1 not idle for 30 minutes within 48 hours"; return 1
}

compress() {  # compress <name> <log dir> <score cache> <limit>
  docker run --rm --name "lmes_$1" --gpus '"device=1"' --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/$2:/app/$2" -v "$PWD/$3:/app/$3" -v "$ADAPTERS:/adapter:ro" \
    -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e USER="$(id -un)" -e LOGNAME="$(id -un)" \
    longmemeval-eval --stage compress --limit "$4" --seed 42 \
      --compressor cpc --cpc-preset mistral --cpc-max-seq-length 6144 --cpc-attention bidirectional \
      --cpc-base Qwen/Qwen3-Embedding-4B --cpc-cache /hf2 --cpc-lora /adapter/qwen3-emb-4b/final \
      --token-budget 4000 --sentence-threshold 20 --recent-turns 4 --min-unit-words 4 \
      --log-dir "$2" --score-cache "$3"
}

mkdir -p logs_lmes_smoke/score_cache logs_lmes/score_cache  # logs/ belongs to root (older containers)
wait_gpu || exit 1
compress smoke logs_lmes_smoke logs_lmes_smoke/score_cache 5 || { echo "$(date) FAIL smoke"; exit 1; }
smoke=$(ls -t logs_lmes_smoke/eval_longmemeval_run*_compress_cpcq-qwen3-emb-4b_b4000.jsonl | head -1)
[ "$(grep -c '"event": "result"' "$smoke")" -eq 5 ] || { echo "$(date) FAIL smoke has not 5 results"; exit 1; }
grep -q '"event": "run_end"' "$smoke" || { echo "$(date) FAIL smoke has no run_end"; exit 1; }
echo "$(date) SMOKE_OK $smoke"

sleep 60  # the smoke's memory is freed; wait the full 30 minutes again only if someone else took GPU 1 meanwhile
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
{ [ -n "$used" ] && [ "$used" -lt 2000 ]; } || wait_gpu || exit 1
compress full logs_lmes logs_lmes/score_cache 500 || { echo "$(date) FAIL full"; exit 1; }
echo "$(date) LMES_CPCQ4B_DONE $(ls -t logs_lmes/eval_longmemeval_run*_compress_cpcq-qwen3-emb-4b_b4000.jsonl | head -1)"
