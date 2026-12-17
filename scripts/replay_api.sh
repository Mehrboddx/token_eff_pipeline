#!/bin/bash
# Replay with a long-context API actor (default Gemini 3.5 Flash-Lite on Vertex): the whole history against the
# 4k excerpts, on a seeded sample of pairs (SAMPLE per template) at one history size. No GPU.
#   1. the local actor's code renders the prompts (longmemeval-eval image, CPU), so every arm's prompt is
#      byte-for-byte the one Qwen3.5-9B read; the full arm is kept although it exceeds the 9B's window;
#   2. act_api answers them (hsc-venv runner, credentials as in scripts/amabench.sh) and stops before CAP dollars;
#   3. score the API actor, and the 9B on the same pairs and arms.
#
#   VERTEX_PROJECT=... SAMPLE=10 SIZES=64000 ARMS=bm25,provence,full CAP=3 bash scripts/replay_api.sh
set -uo pipefail
cd ~/token_eff_pipeline
ROOT="$PWD"
RUN="${RUN:-logs_replay/full}"
API="${API:-logs_replay/api}"
SAMPLE="${SAMPLE:-10}"
SIZES="${SIZES:-64000}"
ARMS="${ARMS:-bm25,provence,full}"
CAP="${CAP:-3}"
MODEL="${MODEL:-vertex_ai/gemini-3.5-flash-lite}"
VERTEX_PROJECT="${VERTEX_PROJECT:?set VERTEX_PROJECT}"
GCP_CREDENTIALS="${GCP_CREDENTIALS:-$ROOT/.gcp_credentials.json}"
mkdir -p "$API"

echo "$(date) rendering prompts: $SAMPLE pairs per template, sizes $SIZES, arms $ARMS"
docker run --rm --name replay_api_prompts --cpus 4 --user "$(id -u):$(id -g)" \
  -v "$PWD/logs_replay:/app/logs_replay" -v "$PWD/third_party/hsc-cache/tiktoken:/tiktoken" \
  -e TIKTOKEN_CACHE_DIR=/tiktoken -e HOME=/tmp -e PYTHONUNBUFFERED=1 \
  --entrypoint python longmemeval-eval -m integrations.replay.act --fixtures "$RUN/fixtures.jsonl" \
  --contexts "$RUN/contexts.jsonl" --out "$API/none.jsonl" --tool target --sizes "$SIZES" --arms "$ARMS" \
  --ignore-fits --sample "$SAMPLE" --prompts-out "$API/prompts.jsonl" || { echo "$(date) FAIL prompts"; exit 1; }
echo "$(date) prompts: $(wc -l < "$API/prompts.jsonl")"

docker run --rm --name replay_api_act --network host --user "$(id -u):$(id -g)" \
  -v "$ROOT:$ROOT" -w "$ROOT" -e HOME="$ROOT/third_party/home" -e PYTHONPATH="$ROOT" \
  -e TIKTOKEN_CACHE_DIR="$ROOT/third_party/hsc-cache/tiktoken" -e PYTHONUNBUFFERED=1 \
  -v "$GCP_CREDENTIALS:/run/secrets/gcp_credentials.json:ro" \
  -e GOOGLE_APPLICATION_CREDENTIALS=/run/secrets/gcp_credentials.json \
  -e VERTEXAI_PROJECT="$VERTEX_PROJECT" -e VERTEXAI_LOCATION=global \
  python:3.12-slim third_party/hsc-venv/bin/python -m integrations.replay.act_api \
  --prompts "$API/prompts.jsonl" --out "$API/actions.jsonl" --model "$MODEL" --cap "$CAP" \
  || { echo "$(date) FAIL act_api"; exit 1; }

# the 9B's replies to the same prompts, for the side-by-side
python3 - "$API/prompts.jsonl" "$RUN/actions.jsonl" "$API/actions_9b.jsonl" <<'EOF'
import json, sys
keys = {(p["pair_id"], p["size"], p["side"], p["arm"]) for p in map(json.loads, open(sys.argv[1]))}
with open(sys.argv[3], "w") as sink:
    for line in open(sys.argv[2]):
        r = json.loads(line)
        if (r["pair_id"], r["size"], r["side"], r["arm"]) in keys and not r["error"]:
            sink.write(line)
EOF

score() {
  docker run --rm --cpus 4 --user "$(id -u):$(id -g)" -v "$PWD/logs_replay:/app/logs_replay" -e HOME=/tmp \
    --entrypoint python longmemeval-eval -m integrations.replay.score --fixtures "$RUN/fixtures.jsonl" \
    --contexts "$RUN/contexts.jsonl" --actions "$1"
}
{ echo "##### API actor: $MODEL"; score "$API/actions.jsonl"
  echo; echo "##### Qwen3.5-9B on the same prompts (the full arm only where it fit the 9B's window)"
  score "$API/actions_9b.jsonl"; } > "$API/score.txt" 2>&1
cat "$API/score.txt"
echo "$(date) spend: $(python3 -c "import json;print(round(sum(json.loads(l).get('cost',0) for l in open('$API/actions.jsonl')),3))")"
echo "$(date) REPLAY_API_DONE"
