"""Output parsing and scoring copied from the release of "Bayes-Sufficient Compression Is Not
Enough: How Does Communication Help Multi-Agent Systems?" (github.com/Yydc/Communication,
commit 64e3bef, MIT License, Copyright (c) 2026 The Authors): code/selector/core/output_parsing.py
(extract_json_object, extract_action_prediction), code/selector/core/near_miss.py and the hit rule
of code/selector/agents/ma_sequential.py. Kept verbatim in behaviour so replayed outputs are scored
exactly as theirs were.
"""

from __future__ import annotations

import ast
import difflib
import json
import re
from typing import Any

RECEIVER_SYSTEM_PROMPT = """You are the RECEIVER agent in a multi-agent coordination system.
You receive a coordination message from the SENDER agent, plus your own local observation.
Your job: decode the message and execute the correct action.

Respond in this JSON format:
{
  "action_type": "<one of: edit, create, delete, run_test, read, configure>",
  "target_artifact": "<file path, test name, or config entry>",
  "rationale": "<brief explanation of why this action>",
  "content": "<actual code/command if applicable>"
}"""

_FENCED_JSON_RE = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.S | re.I)
_VALID_RE = re.compile(r"VALID (target_artifact|action_type) values: (\[.*?\])\s*(?:\n|\]$|\]\s*$)", re.S)


def _balanced_object_candidates(text: str) -> list[str]:
    candidates = []
    for start, ch in enumerate(text):
        if ch != "{":
            continue
        depth, in_string, escape = 0, False, False
        for idx in range(start, len(text)):
            cur = text[idx]
            if in_string:
                if escape:
                    escape = False
                elif cur == "\\":
                    escape = True
                elif cur == '"':
                    in_string = False
                continue
            if cur == '"':
                in_string = True
            elif cur == "{":
                depth += 1
            elif cur == "}":
                depth -= 1
                if depth == 0:
                    candidates.append(text[start : idx + 1])
                    break
    return candidates


def _try_parse_object(candidate: str) -> dict[str, Any] | None:
    candidate = candidate.strip()
    if not candidate:
        return None
    for parser in (json.loads, ast.literal_eval):
        try:
            parsed = parser(candidate)
        except Exception:
            continue
        if isinstance(parsed, dict):
            return parsed
    return None


def _signature(parsed: dict) -> str:
    try:
        return json.dumps(parsed, ensure_ascii=False, sort_keys=True, default=str)
    except Exception:
        return repr(parsed)


def extract_json_object(text: str, preferred_keys: tuple[str, ...] = ()) -> dict[str, Any] | None:
    if not text:
        return None
    text = text.strip()
    candidates, seen = [], set()
    for raw in [text, *reversed(_FENCED_JSON_RE.findall(text)), *_balanced_object_candidates(text)]:
        parsed = _try_parse_object(raw)
        if parsed is None or _signature(parsed) in seen:
            continue
        seen.add(_signature(parsed))
        candidates.append(parsed)
    if not candidates:
        return None

    def score(parsed):
        try:
            size = len(json.dumps(parsed, ensure_ascii=False, default=str))
        except Exception:
            size = len(repr(parsed))
        return (sum(1 for key in preferred_keys if key in parsed), len(parsed), size)

    return max(candidates, key=score)


def extract_action_prediction(text: str) -> dict[str, str] | None:
    parsed = extract_json_object(text, preferred_keys=("action_type", "action", "target_artifact", "target"))
    if parsed is None:
        return None
    return {"action_type": str(parsed.get("action_type", parsed.get("action", ""))).strip(),
            "target_artifact": str(parsed.get("target_artifact", parsed.get("target", ""))).strip()}


def apply_near_miss_correction(value: str, valid_values: list[str]) -> str:
    if not value or not valid_values or value in valid_values:
        return value
    prefix = [c for c in valid_values if c.startswith(value) or value.startswith(c)]
    if prefix:
        return min(prefix, key=lambda item: abs(len(item) - len(value)))
    contains = [c for c in valid_values if c in value or value in c]
    if contains:
        return min(contains, key=lambda item: abs(len(item) - len(value)))
    matches = difflib.get_close_matches(value, valid_values, n=1, cutoff=0.4)
    return matches[0] if matches else value


def candidate_lists(receiver_input: str) -> tuple[list[str], list[str]]:
    """VALID target_artifact / action_type lists from the constraint block of a stored input."""
    artifacts, actions = [], []
    for line in receiver_input.splitlines():
        for name, store in (("VALID target_artifact values: ", artifacts), ("VALID action_type values: ", actions)):
            if line.startswith(name):
                body = line[len(name):].strip()
                body = body[: body.rfind("]") + 1]
                try:
                    store.extend(json.loads(body))
                except json.JSONDecodeError:
                    pass
    return artifacts, actions


def strip_thinking(text: str) -> str:
    """Visible answer of a thinking model: text after the last </think> (whole text if none)."""
    return text.rsplit("</think>", 1)[-1].strip() if "</think>" in text else text.strip()


def score(output: str, receiver_input: str, gold_action: str, gold_artifact: str) -> dict:
    artifacts, actions = candidate_lists(receiver_input)
    pred = extract_action_prediction(strip_thinking(output)) or {"action_type": "", "target_artifact": ""}
    action, artifact = pred["action_type"], pred["target_artifact"]
    if artifact and artifact not in artifacts:
        artifact = apply_near_miss_correction(artifact, artifacts)
    if action and action not in actions:
        action = apply_near_miss_correction(action, actions)
    hit_action, hit_artifact = action == gold_action, artifact == gold_artifact
    return {"action_type_pred": action, "artifact_pred": artifact, "hit_action": hit_action,
            "hit_artifact": hit_artifact, "hit_joint": hit_action and hit_artifact}
