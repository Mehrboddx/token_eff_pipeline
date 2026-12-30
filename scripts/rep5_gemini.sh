#!/bin/bash
# Five repeats of the Gemini answering for the paper's comparisons, on contexts that are already built (CPC and the
# other retrievers are deterministic, so only the answering is repeated). No GPU: Gemini calls and CPU scoring.
# Each repeat answers every arm; repeats run one after another, so model drift over the night hits all arms alike.
#
#   LongMemEval-S, 4k:  CPC-Mem (run 0001), cpcq@4b, original CPC (run 0031)     Gemini 2.5 Flash, temperature 0
#   LoCoMo, 4k:         CPC-Mem (run 0021), original CPC (run 0032)                Gemini 2.5 Flash, temperature 0
#   LongMemEval-V2 Small, 16k: bm25, cpcq@4b, AgentRunbook-R                       Gemini 3.5 Flash-Lite, minimal
#   Project replay, 64k, 54 pairs: bm25, provence, cpcq4b                          Gemini 3.5 Flash-Lite, minimal
#   AMA-Bench held-out (1,920 q): actions, act_cpc, act_bm25                       Gemini 3.5 Flash-Lite, minimal
#
# Scoring: LoCoMo official F1, LongMemEval-V2 official deterministic functions, replay checker. LongMemEval-S and
# AMA-Bench answers are kept for their official judges (GPT-4o; Qwen3-32B or GPT-5.4), which are not connected.
# A repeat starts only if the spend so far plus PER_REP stays under CAP (dollars).
#
#   VERTEX_PROJECT=... bash scripts/rep5_gemini.sh            (SMOKE=1: 3 prompts of each part, into logs_rep_smoke)
set -uo pipefail
cd ~/token_eff_pipeline || exit 1
ROOT="$PWD"
SMOKE="${SMOKE:-0}"
OUT="${OUT:-logs_rep}"
REPS="${REPS:-5}"
if [[ "$SMOKE" == 1 ]]; then OUT=logs_rep_smoke; REPS=1; fi
CAP="${CAP:-140}"
PER_REP="${PER_REP:-27}"
VERTEX_PROJECT="${VERTEX_PROJECT:?set VERTEX_PROJECT}"
GCP_CREDENTIALS="${GCP_CREDENTIALS:-$ROOT/.gcp_credentials.json}"
LITE=vertex_ai/gemini-3.5-flash-lite
mkdir -p "$OUT/lmes" "$OUT/locomo" "$OUT/lmev2" "$OUT/replay" "$OUT/ama" "$OUT/inputs"
CRED=(-v "$GCP_CREDENTIALS:/run/secrets/gcp_credentials.json:ro" -e GOOGLE_APPLICATION_CREDENTIALS=/run/secrets/gcp_credentials.json)

# Inputs: logs_rep_inputs/ holds run 0001's compress log (copied from the workstation; the server's logs/ lacks it).
# the image's own code (CPU only); every data folder it reads or writes is mounted at the same path under /app
image() {
  local name=$1
  shift
  docker run --rm --name "rep5_$name" --cpus 2 --user "$(id -u):$(id -g)" \
    -v "$PWD/logs:/app/logs:ro" -v "$PWD/logs_lmes:/app/logs_lmes:ro" -v "$PWD/logs_rep_inputs:/app/logs_rep_inputs:ro" \
    -v "$PWD/$OUT:/app/$OUT" \
    -v "$PWD/logs_lmev2:/app/logs_lmev2:ro" -v "$PWD/logs_replay:/app/logs_replay:ro" \
    -v "$PWD/third_party/lmev2:/app/third_party/lmev2:ro" -v "$PWD/third_party/lmev2-data:/app/third_party/lmev2-data:ro" \
    -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" -e TIKTOKEN_CACHE_DIR=/tiktoken -e HF_HUB_OFFLINE=1 \
    -e HOME=/tmp -e PYTHONUNBUFFERED=1 "${CRED[@]}" -e GOOGLE_CLOUD_PROJECT="$VERTEX_PROJECT" \
    --entrypoint python longmemeval-eval "$@"
}
# LiteLLM runners (hsc-venv), as scripts/replay_api.sh
api() {
  docker run --rm --network host --user "$(id -u):$(id -g)" \
    -v "$ROOT:$ROOT" -w "$ROOT" -e HOME="$ROOT/third_party/home" -e PYTHONPATH="$ROOT" \
    -e TIKTOKEN_CACHE_DIR="$ROOT/third_party/hsc-cache/tiktoken" -e PYTHONUNBUFFERED=1 "${CRED[@]}" \
    -e VERTEXAI_PROJECT="$VERTEX_PROJECT" -e VERTEXAI_LOCATION=global \
    python:3.12-slim third_party/hsc-venv/bin/python "$@"
}
spend() { python3 scripts/rep5_spend.py "$OUT"; }

# ---- inputs (once)
LMES=("logs_rep_inputs/eval_longmemeval_run0001_compress_cpc-mistral_b4000.jsonl"
      "logs_lmes/eval_longmemeval_run0001_compress_cpcq-qwen3-emb-4b_b4000.jsonl"
      "logs/eval_longmemeval_run0031_compress_cpc-mistral_b4000_paper.jsonl")
LOCOMO=("logs/eval_longmemeval_run0021_compress_locomo_cpc-mistral_b4000.jsonl"
        "logs/eval_longmemeval_run0032_compress_locomo_cpc-mistral_b4000_paper.jsonl")
for f in "${LMES[@]}" "${LOCOMO[@]}"; do
  [[ -s "$f" ]] || { echo "$(date) missing input $f"; exit 1; }
done
LIMIT=()
if [[ "$SMOKE" == 1 ]]; then  # 3 questions of each compress log (run_start + 3 results), same file names
  mkdir -p "$OUT/inputs/s"
  for i in "${!LMES[@]}"; do
    head -4 "${LMES[$i]}" > "$OUT/inputs/s/$(basename "${LMES[$i]}")"
    LMES[$i]="$OUT/inputs/s/$(basename "${LMES[$i]}")"
  done
  for i in "${!LOCOMO[@]}"; do
    head -4 "${LOCOMO[$i]}" > "$OUT/inputs/s/$(basename "${LOCOMO[$i]}")"
    LOCOMO[$i]="$OUT/inputs/s/$(basename "${LOCOMO[$i]}")"
  done
  LIMIT=(--limit 3)
fi

if [[ ! -s "$OUT/lmev2/prompts.jsonl" ]]; then
  image lmev2_prompts -m integrations.lmev2.read --contexts logs_lmev2/arbr/with_small_contexts.jsonl --budgets 16000 \
    --arms bm25,cpcq@4b,arbr --prompts-out "$OUT/lmev2/prompts.jsonl" || { echo "$(date) FAIL lmev2 prompts"; exit 1; }
fi
if [[ ! -s "$OUT/replay/prompts.jsonl" ]]; then
  image replay_prompts -m integrations.replay.act --fixtures logs_replay/full/fixtures.jsonl \
    --contexts logs_replay/full/contexts.jsonl --out "$OUT/replay/none.jsonl" --tool target --sizes 64000 \
    --arms bm25,provence,cpcq4b --ignore-fits --sample 9 --prompts-out "$OUT/replay/prompts.jsonl" \
    || { echo "$(date) FAIL replay prompts"; exit 1; }
fi
REPLAY_PROMPTS="$OUT/replay/prompts.jsonl"
if [[ "$SMOKE" == 1 ]]; then
  head -3 "$OUT/replay/prompts.jsonl" > "$OUT/replay/prompts_s.jsonl"
  REPLAY_PROMPTS="$OUT/replay/prompts_s.jsonl"
fi
if [[ ! -s "$OUT/ama/episodes_heldout.jsonl" ]]; then  # the 160 episodes the pilot never touched
  python3 scripts/rep5_heldout.py logs_ama/episodes.jsonl logs_ama/pilot_episodes.jsonl "$OUT/ama/episodes_heldout.jsonl" "$SMOKE" \
    || { echo "$(date) FAIL ama episodes"; exit 1; }
fi
echo "$(date) inputs ready: lmev2 $(wc -l < "$OUT/lmev2/prompts.jsonl") prompts, replay $(wc -l < "$REPLAY_PROMPTS") prompts"

api_parts() {  # one repeat of the LiteLLM parts, one after another
  local k=$1
  for try in 1 2; do
    api -m integrations.lmev2.read_api --prompts "$OUT/lmev2/prompts.jsonl" --out "$OUT/lmev2/raw_r$k.jsonl" \
      --model "$LITE" --cap 10 "${LIMIT[@]}"
  done
  image "lmev2_rescore_r$k" -m integrations.lmev2.read --rescore "$OUT/lmev2/raw_r$k.jsonl" --out "$OUT/lmev2/answers_r$k.jsonl"
  image "lmev2_score_r$k" -m integrations.lmev2.score --contexts logs_lmev2/arbr/with_small_contexts.jsonl \
    --answers "$OUT/lmev2/answers_r$k.jsonl" --by-budget --pairs arbr:cpcq@4b > "$OUT/lmev2/score_r$k.txt" 2>&1
  for try in 1 2; do
    api -m integrations.replay.act_api --prompts "$REPLAY_PROMPTS" --out "$OUT/replay/actions_r$k.jsonl" --model "$LITE" --cap 2
  done
  image "replay_score_r$k" -m integrations.replay.score --fixtures logs_replay/full/fixtures.jsonl \
    --contexts logs_replay/full/contexts.jsonl --actions "$OUT/replay/actions_r$k.jsonl" \
    --out "$OUT/replay/outcomes_r$k.jsonl" > "$OUT/replay/score_r$k.txt" 2>&1
  for try in 1 2; do
    api -m integrations.amabench.answer --episodes "$OUT/ama/episodes_heldout.jsonl" --contexts logs_ama/contexts.jsonl \
      --conditions actions,act_cpc --out "$OUT/ama/answers_r$k.jsonl" --reader "$LITE"
    api -m integrations.amabench.answer --episodes "$OUT/ama/episodes_heldout.jsonl" \
      --contexts logs_ama/contexts_act_bm25.jsonl --conditions act_bm25 --out "$OUT/ama/answers_r$k.jsonl" --reader "$LITE"
  done
}

# ---- repeats
for k in $(seq 1 "$REPS"); do
  spent=$(spend)
  if python3 -c "import sys; sys.exit(0 if $spent + $PER_REP <= $CAP else 1)"; then
    echo "$(date) repeat $k starts, \$$spent spent so far"
  else
    echo "$(date) STOP before repeat $k: \$$spent spent, cap \$$CAP"
    break
  fi
  # LongMemEval-S and LoCoMo: one answer process per arm, all at once; a second pass retries failed calls.
  # The LiteLLM parts run beside the first pass.
  for pass in 1 2; do
    pids=()
    for f in "${LMES[@]}"; do
      name=$(basename "$f" .jsonl)
      image "lmes_${name:17:40}_r$k" -m eval.longmemeval --stage answer --from-log "$f" \
        --answer-temperature 0 --answer-tag "r$k" --log-dir "$OUT/lmes" --project "$VERTEX_PROJECT" \
        --location us-central1 > "$OUT/lmes/answer_${name}_r${k}_p$pass.log" 2>&1 &
      pids+=($!)
    done
    for f in "${LOCOMO[@]}"; do
      name=$(basename "$f" .jsonl)
      image "locomo_${name:17:40}_r$k" -m eval.longmemeval --stage answer --from-log "$f" \
        --answer-temperature 0 --answer-tag "r$k" --log-dir "$OUT/locomo" --project "$VERTEX_PROJECT" \
        --location us-central1 > "$OUT/locomo/answer_${name}_r${k}_p$pass.log" 2>&1 &
      pids+=($!)
    done
    if [[ $pass == 1 ]]; then
      api_parts "$k" > "$OUT/api_r$k.log" 2>&1 &
      pids+=($!)
    fi
    wait "${pids[@]}"
  done
  echo "$(date) repeat $k done, \$$(spend) spent"
done

image summary -m analysis.rep5_summary --root "$OUT" > "$OUT/summary.txt" 2>&1
cat "$OUT/summary.txt"
echo "$(date) spend: \$$(spend)"
echo "$(date) REP5_DONE"
