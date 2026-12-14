#!/bin/bash
# LongMemEval-V2 Small (integrations/lmev2) on GPU 1 only, one job at a time, after the replay queue. Downloads
# the pinned official repository and the text data (no screenshots) into third_party/, builds the text view,
# then the arms (none, random, bm25 on the CPU; cpc and dense on GPU 1), the Qwen3.5-9B reader, the score.
# LIMIT=5 answers 5 questions per domain (a smoke test; the cpc and dense indexes are still built in full).
#
#   LIMIT=5 OUT=logs_lmev2/smoke bash scripts/lmev2_queue.sh
#   cp scripts/lmev2_queue.sh queue_out/ && OUT=logs_lmev2/small nohup bash queue_out/lmev2_queue.sh > queue_out/lmev2.log 2>&1 &
cd ~/token_eff_pipeline
OUT="${OUT:-logs_lmev2/smoke}"
LIMIT="${LIMIT:-0}"
REPO_COMMIT=2cc8c540bdb87fe6761629b585e727e1c4704520
HF_DATA=https://huggingface.co/datasets/xiaowu0162/longmemeval-v2/resolve/main

if [ ! -d third_party/lmev2 ]; then
  git clone -q https://github.com/xiaowu0162/LongMemEval-V2 third_party/lmev2 && git -C third_party/lmev2 checkout -q "$REPO_COMMIT" \
    || { echo "$(date) FAIL clone"; exit 1; }
fi
mkdir -p third_party/lmev2-data/haystacks
for f in questions.jsonl haystacks/lme_v2_small.json haystacks/lme_v2_medium.json trajectories.jsonl checksums.sha256; do
  [ -s "third_party/lmev2-data/$f" ] || curl -sfL -o "third_party/lmev2-data/$f" "$HF_DATA/$f" || { echo "$(date) FAIL download $f"; exit 1; }
done
(cd third_party/lmev2-data && grep -E " (questions.jsonl|trajectories.jsonl|haystacks/lme_v2_small.json)$" checksums.sha256 \
  | sha256sum -c --quiet) || { echo "$(date) FAIL checksums"; exit 1; }

while pgrep -f replay_queue.sh >/dev/null || docker ps --format '{{.Names}}' | grep -qE '^(cpc-compress|amabench_local_|squeez_eval|replay_|lmev2_)'; do sleep 120; done
used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
for _ in $(seq 1 72); do
  [ -n "$used" ] && [ "$used" -lt 2000 ] && break
  echo "$(date) GPU1 busy or unavailable (${used:-nvidia-smi failed}), waiting"; sleep 300
  used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
done
[ -n "$used" ] && [ "$used" -lt 2000 ] || { echo "$(date) GPU1 still busy or unavailable, giving up"; exit 1; }

mkdir -p "$OUT" third_party/replay-hf
lme() {  # lme <name> <gpu: yes|no> <module> <args...>
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "lmev2_$name" "${flags[@]}" --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/lmev2:/app/third_party/lmev2:ro" \
    -v "$PWD/third_party/lmev2-data:/app/third_party/lmev2-data:ro" \
    -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken -e DENSE_CACHE=/hf2 \
    -e HF_HOME=/hf -e HOME=/tmp -e HF_TOKEN -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
check() {  # check <file> <step>
  n=$(grep -c '"error": "[^"]' "$1" 2>/dev/null || true); echo "$(date) $2 done, rows with errors: ${n:-0}"
  [ "${n:-0}" -eq 0 ] || { echo "$(date) $2 had errors, stopping"; grep '"error": "[^"]' "$1" | head -3; exit 1; }
}

[ -s logs_lmev2/units/enterprise_small.units.jsonl.gz ] || lme units no integrations.lmev2.data --out logs_lmev2/units \
  || { echo "$(date) FAIL units"; exit 1; }
ctx() { lme "ctx_$1" "$2" integrations.lmev2.contexts --units logs_lmev2/units --out "$OUT/contexts.jsonl" --limit "$LIMIT" --arms "$3"; }
ctx cpu no none,random,bm25 || { echo "$(date) FAIL cpu arms"; exit 1; }; check "$OUT/contexts.jsonl" "cpu arms"
ctx cpc yes cpc || { echo "$(date) FAIL cpc"; exit 1; }; check "$OUT/contexts.jsonl" "cpc"
ctx dense yes dense || { echo "$(date) FAIL dense"; exit 1; }; check "$OUT/contexts.jsonl" "dense"
lme read yes integrations.lmev2.read --contexts "$OUT/contexts.jsonl" --out "$OUT/answers.jsonl" \
  || { echo "$(date) FAIL reader"; exit 1; }
check "$OUT/answers.jsonl" "reader"
lme score no integrations.lmev2.score --contexts "$OUT/contexts.jsonl" --answers "$OUT/answers.jsonl" > "$OUT/score.txt" 2>&1
cat "$OUT/score.txt"
echo "$(date) LMEV2_DONE $OUT"
