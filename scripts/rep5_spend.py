"""Gemini spend so far in a repeats folder (scripts/rep5_gemini.sh), from the token counts each runner records.
Standard library only (runs on the host). Prices: $0.30 per million input tokens, $2.50 per million output tokens
(thinking counted as output), as the runners' own estimates.

    python3 scripts/rep5_spend.py logs_rep
"""
import json
import sys
from pathlib import Path

PRICE_IN, PRICE_OUT = 0.30e-6, 2.50e-6


def records(path):
    with open(path, encoding="utf-8") as lines:
        for line in lines:
            try:
                yield json.loads(line)
            except json.JSONDecodeError:  # a line still being written
                continue


def main():
    root = Path(sys.argv[1] if len(sys.argv) > 1 else "logs_rep")
    parts = {}
    for path in root.glob("*/gemini_runs/*.jsonl"):  # eval.longmemeval answer stage
        total = 0.0
        for r in records(path):
            usage = r.get("usage") or {}
            out = (usage.get("output_tokens") or 0) + (usage.get("thinking_tokens") or 0)
            total += (usage.get("prompt_tokens") or 0) * PRICE_IN + out * PRICE_OUT
        parts[str(path)] = total
    for pattern in ("lmev2/raw_r*.jsonl", "replay/actions_r*.jsonl"):  # API runners record their cost
        for path in root.glob(pattern):
            parts[str(path)] = sum(r.get("cost", 0.0) for r in records(path))
    for path in root.glob("ama/answers_r*.jsonl"):
        parts[str(path)] = sum((r.get("prompt_tokens") or 0) * PRICE_IN + (r.get("completion_tokens") or 0) * PRICE_OUT
                               for r in records(path))
    if "-v" in sys.argv:
        for name, cost in sorted(parts.items()):
            print(f"{cost:8.2f}  {name}", file=sys.stderr)
    print(f"{sum(parts.values()):.2f}")


if __name__ == "__main__":
    main()
