#!/bin/bash
# The rest of the paper's tests (always_on_evaluation.tex), queued behind PAST-Bench, GPU 1 only, one job at a time:
#   A. archive growth on LongMemEval-V2 (integrations/lmev2/growth.py): bm25 vs cpcq@4b over nested subsets of
#      each question's Medium haystack, answer in context at 4k-64k, latency, storage, ingestion; 9B reader at 16k;
#   B. PAST-Bench native sequential condition (integrations/pastbench/run.py native_*): bm25, cpcq, llm each build
#      their own history; rounds of native_contexts (4B) and native_run (9B);
#   C. AgentRunbook-R on Small (integrations/lmev2/arbr.py): llm, embed, final passes; 9B reader at 16k and 32k,
#      scored beside the Small bm25 and cpcq@4b answers.
# Each test smokes first and stops on errors (that test only: the others still run); each waits for GPU 1 to be idle for 30 minutes (it is shared).
#
#   setsid nohup bash queue_out/tex_tests.sh > queue_out/tex_tests.log 2>&1 < /dev/null &
cd ~/token_eff_pipeline
BASE="${BASE:-Qwen/Qwen3-Embedding-4B}"
ADAPTER="${ADAPTER:-logs_lmev2/budget/cpctrain/qwen3-emb-4b}"
ONLY="${ONLY:-ABC}"

run() {  # run <name> <gpu: yes|no> <module> <args...>
  name=$1; gpu=$2; shift 2
  flags=()
  [ "$gpu" = yes ] && flags=(--gpus '"device=1"')
  docker run --rm --name "tex_$name" "${flags[@]}" --cpus 4 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2" -v "$PWD/third_party/lmev2:/app/third_party/lmev2:ro" \
    -v "$PWD/third_party/lmev2-data:/app/third_party/lmev2-data:ro" \
    -v "$PWD/logs_pastbench:/app/logs_pastbench" -v "$PWD/third_party/PAST-Bench:/app/third_party/PAST-Bench" \
    -v "$HOME/.cache/huggingface:/hf" -v "$PWD/third_party/replay-hf:/hf2" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken -e DENSE_CACHE=/hf2 \
    -e HF_HOME=/hf -e HF_HUB_OFFLINE=1 -e USE_HUB_KERNELS=NO -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
    -e PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True -e OPENAI_API_KEY=unused \
    -e USER="$(id -un)" -e LOGNAME="$(id -un)" -e TORCHINDUCTOR_CACHE_DIR=/tmp/torchinductor -e TRITON_CACHE_DIR=/tmp/triton \
    --entrypoint python longmemeval-eval -m "$@"
}
pb() {  # pb <name> <stage> <out> <args...>: PAST-Bench's run.py
  name=$1; stage=$2; out=$3; shift 3
  gpu=yes
  [ "$stage" = native_status ] || [ "$stage" = native_summary ] && gpu=no
  run "$name" "$gpu" integrations.pastbench.run "$stage" --out "$out" --pastbench /app/third_party/PAST-Bench \
    --cpcq-base "$BASE" --cpcq-adapter "/app/$ADAPTER" --cpcq-cache /hf2 "$@"
}
check() {  # check <file> <step>: stop on any row with an error
  n=$(grep -c '"error": "[^"]' "$1" 2>/dev/null || true); echo "$(date) $2: $(wc -l < "$1" 2>/dev/null || echo 0) rows, ${n:-0} with errors"
  [ "${n:-0}" -eq 0 ] || { echo "$(date) FAIL $2 had errors"; grep '"error": "[^"]' "$1" | head -3 | cut -c1-400; exit 1; }
}
wait_gpu() {  # GPU 1 shared: idle (< 2 GB used) for 30 minutes straight, at most 48 hours
  while pgrep -f "queue_out/pastbench.sh|lmev2_medium.sh" >/dev/null \
      || docker ps --format '{{.Names}}' | grep -qE '^(pastbench_|lmev2_|replay_|amabench_local_)'; do sleep 120; done
  idle=0
  for _ in $(seq 1 576); do
    used=$(nvidia-smi --query-gpu=memory.used --format=csv,noheader,nounits -i 1)
    if [ -n "$used" ] && [ "$used" -lt 2000 ]; then idle=$((idle + 1)); else idle=0; fi
    [ "$idle" -ge 6 ] && return 0
    [ "$idle" -eq 0 ] && echo "$(date) GPU1 in use (${used:-nvidia-smi failed} MiB), waiting"
    sleep 300
  done
  echo "$(date) FAIL GPU1 not idle for 30 minutes within 48 hours"; exit 1
}

echo "$(date) tex tests: $ONLY"

if [[ "$ONLY" == *A* ]]; then (  # a subshell: a failure stops this test only
  echo "$(date) A. archive growth on LongMemEval-V2"
  wait_gpu
  S=logs_lmev2/growth_smoke; mkdir -p $S
  run growth_smoke yes integrations.lmev2.growth --units logs_lmev2/units --out $S --domains web --limit 3 \
    --bm25-sample 1 --cpcq-base "$BASE" --cpcq-adapter "$ADAPTER" --cpcq-cache /hf2 || { echo "$(date) FAIL growth smoke"; exit 1; }
  check $S/rows.jsonl "growth smoke"
  run growth_smoke_read yes integrations.lmev2.read --units logs_lmev2/units --tier medium --contexts $S/rows.jsonl \
    --out $S/answers.jsonl --budgets 16000 || { echo "$(date) FAIL growth smoke read"; exit 1; }
  check $S/answers.jsonl "growth smoke read"
  run growth_smoke_sum no integrations.lmev2.growth --out $S --summary --answers $S/answers.jsonl
  echo "$(date) GROWTH_SMOKE_DONE"
  G=logs_lmev2/growth; mkdir -p $G
  ok=""
  for attempt in 1 2; do
    run growth yes integrations.lmev2.growth --units logs_lmev2/units --out $G --cpcq-base "$BASE" \
      --cpcq-adapter "$ADAPTER" --cpcq-cache /hf2 && { ok=1; break; }
    echo "$(date) growth attempt $attempt failed"
  done
  [ -n "$ok" ] || { echo "$(date) FAIL growth"; exit 1; }
  check $G/rows.jsonl "growth"
  ok=""
  for attempt in 1 2; do
    run growth_read yes integrations.lmev2.read --units logs_lmev2/units --tier medium --contexts $G/rows.jsonl \
      --out $G/answers.jsonl --budgets 16000 && { ok=1; break; }
    echo "$(date) growth read attempt $attempt failed"
  done
  [ -n "$ok" ] || { echo "$(date) FAIL growth read"; exit 1; }
  check $G/answers.jsonl "growth read"
  run growth_sum no integrations.lmev2.growth --out $G --summary --answers $G/answers.jsonl > $G/summary.txt 2>&1
  cat $G/summary.txt
  echo "$(date) GROWTH_DONE"
); fi

native() {  # native <tag> <out> <args...>: rounds until nothing is pending
  tag=$1; out=$2; shift 2
  for round in $(seq 1 30); do
    pending=$(pb "${tag}_status" native_status "$out" "$@" 2>/dev/null | grep -o 'NATIVE_PENDING [0-9]*' | awk '{print $2}')
    echo "$(date) $tag round $round: ${pending:-?} episodes pending"
    [ "${pending:-1}" -eq 0 ] && break
    pb "${tag}_ctx" native_contexts "$out" "$@" || { echo "$(date) FAIL $tag native_contexts"; exit 1; }
    pb "${tag}_run" native_run "$out" "$@" || { echo "$(date) FAIL $tag native_run"; exit 1; }
    e=$(grep -c '"error": "[^"]' "$out/native_runs.jsonl" 2>/dev/null || true); t=$(wc -l < "$out/native_runs.jsonl")
    echo "$(date) $tag round $round: $t runs, ${e:-0} with errors"
    [ "${e:-0}" -gt $((t / 10 + 2)) ] && { echo "$(date) FAIL $tag too many errors"; grep '"error": "[^"]' "$out/native_runs.jsonl" | head -3 | cut -c1-300; exit 1; }
  done
  pb "${tag}_summary" native_summary "$out" "$@" > "$out/native_summary.txt.log" 2>&1
  cat "$out/native_summary.txt"
}

if [[ "$ONLY" == *B* ]]; then (  # a subshell: a failure stops this test only
  echo "$(date) B. PAST-Bench native sequential condition"
  [ -s logs_pastbench/full/base.jsonl ] || { echo "$(date) FAIL no PAST-Bench base runs"; exit 1; }
  wait_gpu
  mkdir -p logs_pastbench/native_smoke
  native native_smoke logs_pastbench/native_smoke --families SM02_constraint_retention
  echo "$(date) NATIVE_SMOKE_DONE"
  native native logs_pastbench/full
  echo "$(date) NATIVE_DONE"
); fi

if [[ "$ONLY" == *C* ]]; then (  # a subshell: a failure stops this test only
  echo "$(date) C. AgentRunbook-R on LongMemEval-V2 Small"
  wait_gpu
  S=logs_lmev2/arbr_smoke; mkdir -p $S
  for phase in llm embed final; do
    gpu=yes
    run "arbr_smoke_$phase" $gpu integrations.lmev2.arbr --phase $phase --out $S --domains web --limit 2 \
      --limit-trajectories 3 --embedder-cache /hf2 || { echo "$(date) FAIL arbr smoke $phase"; exit 1; }
  done
  check $S/contexts.jsonl "arbr smoke"
  [ -s $S/contexts.jsonl ] || { echo "$(date) FAIL arbr smoke wrote no contexts"; exit 1; }
  echo "$(date) ARBR_SMOKE_DONE"
  A=logs_lmev2/arbr; mkdir -p $A
  for phase in llm embed final; do
    ok=""
    for attempt in 1 2; do
      run "arbr_$phase" yes integrations.lmev2.arbr --phase $phase --out $A --embedder-cache /hf2 && { ok=1; break; }
      echo "$(date) arbr $phase attempt $attempt failed"
    done
    [ -n "$ok" ] || { echo "$(date) FAIL arbr $phase"; exit 1; }
  done
  check $A/contexts.jsonl "arbr contexts"
  ok=""
  for attempt in 1 2; do
    run arbr_read yes integrations.lmev2.read --contexts $A/contexts.jsonl --out $A/answers.jsonl \
      --budgets 16000,32000 && { ok=1; break; }
    echo "$(date) arbr read attempt $attempt failed"
  done
  [ -n "$ok" ] || { echo "$(date) FAIL arbr read"; exit 1; }
  check $A/answers.jsonl "arbr read"
  # beside the Small answers of bm25 and cpcq@4b at the same budgets (same reader, questions and scoring)
  grep -hE '"arm": "(bm25|cpcq@4b)"' logs_lmev2/budget/kept4b.jsonl | grep -E '"budget": (16000|32000)' > $A/with_small_contexts.jsonl
  cat $A/contexts.jsonl >> $A/with_small_contexts.jsonl
  grep -hE '"arm": "(bm25|cpcq@4b)/(16k|32k)"' logs_lmev2/budget/answers4b.jsonl > $A/with_small_answers.jsonl
  cat $A/answers.jsonl >> $A/with_small_answers.jsonl
  run arbr_summary no integrations.lmev2.arbr --phase summary --out $A > $A/summary.txt 2>&1
  run arbr_score no integrations.lmev2.score --contexts $A/with_small_contexts.jsonl --answers $A/with_small_answers.jsonl \
    --by-budget --pairs arbr:cpcq@4b >> $A/summary.txt 2>&1
  cat $A/summary.txt
  echo "$(date) ARBR_DONE"
); fi
echo "$(date) TEX_TESTS_DONE"
