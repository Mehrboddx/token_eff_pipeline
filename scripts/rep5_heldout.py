"""AMA-Bench episodes the pilot never touched (the paper's held-out set), for scripts/rep5_gemini.sh.
Standard library only. With smoke = 1: one episode and its first 3 questions.

    python3 scripts/rep5_heldout.py logs_ama/episodes.jsonl logs_ama/pilot_episodes.jsonl OUT.jsonl 0
"""
import json
import sys

episodes, pilot_path, out, smoke = sys.argv[1:5]
pilot = {json.loads(line)["episode_id"] for line in open(pilot_path, encoding="utf-8")}
kept = [line for line in open(episodes, encoding="utf-8") if json.loads(line)["episode_id"] not in pilot]
if smoke == "1":
    first = json.loads(kept[0])
    first["qa_pairs"] = first["qa_pairs"][:3]
    kept = [json.dumps(first) + "\n"]
with open(out, "w", encoding="utf-8") as sink:
    sink.writelines(kept)
print(f"{len(kept)} held-out episodes, {sum(len(json.loads(k)['qa_pairs']) for k in kept)} questions")
