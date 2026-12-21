#!/bin/bash
# The project-event replay with the CPC-trained Qwen3-Embedding-4B (cpcq4b; adapter from scripts/cpcq4b.sh, no
# new training) as one more arm of the finished runs, through replay_add_arm.sh: the compressor service loads the
# 4B base and the adapter instead of CPC-Mistral. First the smoke run (logs_replay/smoke), then the full run's
# 16k and 64k histories (logs_replay/full), scored against every earlier arm (bm25 is the baseline).
# REPLAY_ARM and ADAPTER name another arm and adapter (cpcagent4b.sh: cpcqagent, the agent-data adapter); the arm
# name must start with cpcq (contexts.py then ranks with the service at Provence weight 0) and hold no "@".
#
#   cp scripts/replay_cpcq4b.sh queue_out/ && setsid nohup bash queue_out/replay_cpcq4b.sh > queue_out/replay_cpcq4b.log 2>&1 &
cd ~/token_eff_pipeline
ARM_NAME="${REPLAY_ARM:-cpcq4b}"
ADAPTER="${ADAPTER:-$PWD/logs_lmev2/budget/cpctrain/qwen3-emb-4b}"
[ -f "$ADAPTER/final/adapter_config.json" ] || { echo "no adapter in $ADAPTER"; exit 1; }
export CPC_SERVER_FLAGS="-v $PWD/third_party/replay-hf:/hf2 -v $ADAPTER:/adapter:ro -e HF_HUB_OFFLINE=1"
export CPC_SERVER_ARGS="--cpc-base Qwen/Qwen3-Embedding-4B --cpc-cache /hf2 --cpc-lora /adapter/final"

ARM=$ARM_NAME SIZES=16000 OUT=logs_replay/smoke bash scripts/replay_add_arm.sh || { echo "$(date) FAIL smoke"; exit 1; }
grep "\"arm\": \"$ARM_NAME\"" logs_replay/smoke/contexts.jsonl | grep -q '"error": "[^"]' && { echo "$(date) smoke contexts have errors"; exit 1; }
ARM=$ARM_NAME SIZES=16000,64000 OUT=logs_replay/full bash scripts/replay_add_arm.sh || { echo "$(date) FAIL full"; exit 1; }
echo "$(date) REPLAY_${ARM_NAME}_DONE"
