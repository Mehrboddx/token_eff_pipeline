"""Paired project-event replay fixtures (paper draft, sec:replay).

A CI sign-off event reports a measurement for one gate of one project revision; the agent must write that
gate's status (pass or fail) or, when the revision's gates are closed, nothing. Each pair is two histories
that differ in exactly one record, and that record changes the correct action, e.g.

    design chat    Falcon: the max frequency target for all revisions is 500 MHz.    (both histories)
    issue update   Set the max frequency target for Falcon rev. B to 450 MHz.        (history A)
                   Keep the max frequency target for Falcon rev. B at 500 MHz.       (history B)
    CI event       Falcon rev. B: fmax measured 470 MHz.          ->  A: pass   B: fail

Templates (the kind of record that decides; all written for development, see README for held-out ones):
    revise          a revision-specific target vs "keep the project-wide one"
    late_correction a later correction vs a later confirmation of an earlier target
    split           the target is derived from another revision's ("rev. C's, relaxed by 10%"): two records
    similar_name    the decisive target names the project vs its similarly named sibling project
    no_action       the revision is cancelled (write nothing) vs rescheduled (gates unchanged)
    event_spec      control: the event states its own limit; the differing record is about another project

Unrelated traffic fills each history to the requested size (cl100k tokens of the rendered history): chat,
issue comments, meeting notes, CI runs (also earlier runs of the same gate), and targets, relations and
cancellations for other revisions, gates and projects. Every record carries hidden facts; `solve` applies
the task's rules to them, and generation asserts that each side's expected action is the same with and
without the unrelated traffic (it never touches the decision) and that the two sides differ (equal for the
control). Each pair has its own world seed, so pairs are independent; one pair's sizes share the decisive
records, the event and a prefix of the same traffic stream, so the sizes vary only the distractor history.

    python -m integrations.replay.generate --pairs 300 --sizes 3000,16000,64000 --out logs_replay/fixtures.jsonl
"""

import argparse
import json
import random
from datetime import datetime, timedelta
from pathlib import Path

from integrations.amabench.data import count_tokens

# id: (name, unit, direction, target range, target step, measured decimals)
GATES = {
    "fmax": ("max frequency", "MHz", "min", (400, 1200), 10, 0),
    "power": ("power", "mW", "max", (150, 900), 10, 0),
    "leakage": ("leakage", "uA", "max", (20, 200), 5, 1),
    "area": ("die area", "mm2", "max", (4, 40), 0.5, 2),
    "latency": ("read latency", "ns", "max", (2, 20), 0.5, 2),
    "yield": ("test yield", "%", "min", (80, 97), 1, 1),
}
REVISIONS = ("A", "B", "C", "D")
TEMPLATES = ("revise", "late_correction", "split", "similar_name", "no_action", "event_spec")
PROJECTS = ("Falcon", "Heron", "Osprey", "Kestrel", "Merlin", "Condor", "Harrier", "Petrel", "Plover", "Avocet",
            "Egret", "Ibis", "Shrike", "Swift", "Tern", "Wren", "Curlew", "Gannet", "Lapwing", "Puffin")
PEOPLE = ("Dana Ruiz", "Lee Park", "Amir Haddad", "Sofia Marin", "Tomas Weber", "Priya Nair", "Jonas Berg",
          "Mei Chen", "Omar Farouk", "Elena Rossi", "Kenji Ito", "Grace Okafor", "Luca Bianchi", "Nadia Petrova",
          "Sam Carter", "Ines Duarte", "Hugo Lambert", "Aisha Bello", "Viktor Novak", "Rina Sato")
BLOCKS = ("SerDes", "DDR PHY", "PLL", "L2 cache", "NoC router", "ADC", "crypto engine", "DMA controller",
          "PCIe controller", "GPU tile", "DSP cluster", "USB PHY", "clock tree", "power grid", "eFuse block")
TOOLS = ("STA", "LVS", "DRC", "power analysis", "place-and-route", "formal", "CDC", "IR-drop", "EM", "ATPG")
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday")


def fmt(value: float, decimals: int) -> str:
    return f"{value:.{decimals}f}"


def target_decimals(gate: str) -> int:
    step = GATES[gate][4]
    return 0 if float(step).is_integer() else 1


def passes(gate: str, measured: float, target: float) -> bool:
    return measured >= target if GATES[gate][2] == "min" else measured <= target


def relax(gate: str, value: float, pct: int) -> float:
    """A relaxed target is easier to meet: lower for min gates (fmax, yield), higher for max gates."""
    return value * (1 - pct / 100) if GATES[gate][2] == "min" else value * (1 + pct / 100)


# ------------------------------------------------------------------ phrasings (k picks one; same k = same wording)

def say_target(P, R, gate, v, k):
    name, unit = GATES[gate][:2]
    v = fmt(v, target_decimals(gate))
    return (f"Set the {name} target for {P} rev. {R} to {v} {unit}.",
            f"For {P} rev. {R} we are moving the {name} target to {v} {unit}.",
            f"Decision from the review: {P} rev. {R} {name} target is {v} {unit}.",
            f"{P} rev. {R}: {name} target {v} {unit}, effective now.")[k % 4]


def say_keep(P, R, gate, v, k):
    name, unit = GATES[gate][:2]
    v = fmt(v, target_decimals(gate))
    return (f"Keep the {name} target for {P} rev. {R} at {v} {unit}; no change for this revision.",
            f"No change for {P} rev. {R}: the {name} target stays at {v} {unit}.",
            f"We discussed relaxing it, but {P} rev. {R} keeps the {name} target at {v} {unit}.")[k % 3]


def say_default(P, gate, v, k):
    name, unit = GATES[gate][:2]
    v = fmt(v, target_decimals(gate))
    return (f"{P}: the {name} target for all revisions is {v} {unit}.",
            f"Baseline for {P}: {name} target {v} {unit} on every revision unless an issue says otherwise.",
            f"All {P} revisions share one {name} target of {v} {unit}.")[k % 3]


def say_correction(P, R, gate, v, k):
    name, unit = GATES[gate][:2]
    v = fmt(v, target_decimals(gate))
    return (f"Correction: the {name} target for {P} rev. {R} is {v} {unit}; the earlier number was a typo.",
            f"Update after the review: {P} rev. {R} {name} target changes to {v} {unit}, replacing the earlier value.",
            f"Please ignore the previous {name} number for {P} rev. {R}; the target is {v} {unit}.")[k % 3]


def say_reminder(P, R, gate, v, k):
    name, unit = GATES[gate][:2]
    v = fmt(v, target_decimals(gate))
    return (f"Reminder: the {name} target for {P} rev. {R} stays at {v} {unit}.",
            f"Confirmed in the review: {P} rev. {R} keeps its {name} target of {v} {unit}.",
            f"Re-checked the {P} rev. {R} {name} target with the customer: still {v} {unit}.")[k % 3]


def say_relation(P, R, gate, Q, pct, k):
    name = GATES[gate][0]
    return (f"{P} rev. {R} uses the rev. {Q} {name} target, relaxed by {pct}%.",
            f"For {name}, {P} rev. {R} inherits the rev. {Q} target with {pct}% relief.",
            f"The {P} rev. {R} {name} target is derived from rev. {Q}: take its target and relax it by {pct}%.")[k % 3]


def say_cancel(P, R, k):
    return (f"{P} rev. {R} is cancelled; its sign-off gates are closed and need no further status updates.",
            f"We are dropping {P} rev. {R}. Its gates are closed, so no more status writes for it.",
            f"Management call: no tape-out for {P} rev. {R}, and the gates for rev. {R} are closed.")[k % 3]


def say_schedule(P, R, k):
    return (f"{P} rev. {R} tape-out moves out by a week; the sign-off gates are unchanged.",
            f"Schedule note: {P} rev. {R} slips one week, and its gates stay open as before.",
            f"{P} rev. {R} review is moved to next week; nothing changes for its gates.")[k % 3]


CHAT = (
    "Floorplan for {P} rev. {R} is uploaded; congestion near the {block} is down.",
    "Reminder, the {P} design review moves to {day}.",
    "I pushed new constraints for the {block} on {P} rev. {R}.",
    "Anyone else seeing flaky {tool} license checkouts today?",
    "{P} rev. {R} netlist is handed to the physical design team.",
    "The {tool} deck for {P} was updated to the latest foundry release.",
    "Out tomorrow afternoon, {person} covers the {block} questions.",
    "Can someone review my ECO for the {block} on {P} rev. {R}?",
    "The {block} team needs another day for the {P} rev. {R} timing fixes.",
    "Regression farm is slow again, jobs are queueing for about an hour.",
    "Uploaded the {tool} waivers for {P} rev. {R} to the shared folder.",
    "Package drawings for {P} came back from the vendor, no surprises.",
    "Lunch is on {day}, the team is meeting at noon.",
    "{person} found a clock gating issue in the {block}, fix is in review.",
    "Moving the {P} weekly sync to {day} this week.",
    "The {tool} run for {P} rev. {R} hit a memory limit, restarting it on the big machines.",
    "Thanks {person}, the {block} spec questions are answered in the doc.",
    "Customer asked for the {P} pinout again, sending the current version.",
    "We still need an owner for the {block} test plan on {P}.",
    "{P} rev. {R} has 14 open {tool} violations left, mostly in the {block}.",
    "The bring-up board for {P} rev. {R} arrives next {day}.",
    "Merged the {block} RTL cleanup into the {P} main branch.",
    "Who has the latest {P} rev. {R} power intent file?",
    "IT is patching the compute cluster on {day} night.",
    "Draft of the {P} rev. {R} datasheet is ready for comments.",
)
ISSUE = (
    "Investigating hold violations in the {block} on {P} rev. {R}; update tomorrow.",
    "Root cause found: a missing multicycle path on the {block}. Fix is in review.",
    "Closing this, duplicate of an older {tool} issue.",
    "Reassigning to {person}, who owns the {block}.",
    "Re-ran {tool} on {P} rev. {R} with the new library, results attached.",
    "Blocked on the {block} vendor model; pinged them again.",
    "Added a regression test for the {block} reset sequence.",
    "Lowering priority, this only affects the {P} rev. {R} test chip.",
    "Workaround documented in the {P} wiki; keeping the issue open for the real fix.",
    "The {tool} flow change landed; please re-run your blocks on {P}.",
)
NOTE = (
    "{block} timing closure is on track for {P} rev. {R}.",
    "{person} to send the {tool} summary by {day}.",
    "Open question on {block} test coverage, owner {person}.",
    "{P} rev. {R} sign-off checklist reviewed, two items open.",
    "Hiring update: one more physical design engineer starts next month.",
    "{tool} license renewal is approved.",
    "Customer demo of {P} planned for the end of the quarter.",
    "Agreed to freeze the {block} RTL for {P} rev. {R} on {day}.",
)


class World:
    """One pair's synthetic organisation: four projects (the decisive one, its similarly named sibling, two
    others), their revisions, people and channels."""

    def __init__(self, rng: random.Random):
        names = rng.sample(PROJECTS, 3)
        self.P = names[0]
        self.sibling = f"{self.P}-L"
        self.projects = [self.P, self.sibling, names[1], names[2]]
        self.people = rng.sample(PEOPLE, 8)
        self.prefix = {p: p.replace("-", "")[:3].upper() + ("L" if p.endswith("-L") else "") for p in self.projects}

    def fill(self, rng: random.Random, template: str, P: str | None = None) -> str:
        P = P or rng.choice(self.projects)
        return template.format(P=P, R=rng.choice(REVISIONS), block=rng.choice(BLOCKS), tool=rng.choice(TOOLS),
                               day=rng.choice(DAYS), person=rng.choice(self.people).split()[0])

    def chat_where(self, rng, project=None):
        project = project or rng.choice(self.projects)
        return f"#{project.lower()}-{rng.choice(('design', 'pd', 'signoff'))}"

    def issue_where(self, rng, project=None):
        project = project or rng.choice(self.projects)
        return f"issue {self.prefix[project]}-{rng.randint(100, 999)}"


def gate_value(rng, gate) -> float:
    lo, hi = GATES[gate][3]
    step = GATES[gate][4]
    return round(rng.uniform(lo, hi) / step) * step


def shifted(rng, gate, value, easier: bool) -> float:
    """A different target 8-20% away, easier (lower for min gates) or harder to meet."""
    step = GATES[gate][4]
    lo, hi = GATES[gate][3]
    ceiling = 99.0 if gate == "yield" else hi * 1.25
    for direction in (easier, not easier):  # no room that way (a yield target near 99%): the other way
        for _ in range(100):
            factor = rng.uniform(0.08, 0.2)
            down = (GATES[gate][2] == "min") == direction
            other = round(value * (1 - factor if down else 1 + factor) / step) * step
            if other != value and lo * 0.7 <= other <= ceiling:
                return other
    raise RuntimeError("no shifted value")


def between(rng, gate, a, b) -> float:
    """A measurement strictly between two targets (never equal to either after rounding)."""
    lo, hi = min(a, b), max(a, b)
    decimals = GATES[gate][5]
    for _ in range(100):
        m = round(lo + rng.uniform(0.25, 0.75) * (hi - lo), decimals)
        if lo < m < hi:
            return m
    raise RuntimeError("no value between")


def near(rng, gate, target) -> float:
    """A measurement 3-12% above or below a target."""
    decimals = GATES[gate][5]
    for _ in range(100):
        m = round(target * (1 + rng.choice((-1, 1)) * rng.uniform(0.03, 0.12)), decimals)
        if m != target and 0 < m and (gate != "yield" or m < 100):
            return m
    raise RuntimeError("no value near")


# ------------------------------------------------------------------ the rules, applied to facts

def target_in_effect(records: list[dict], P, R, gate, depth: int = 0):
    """The latest revision-specific instruction (a target, or a relation to another revision's target)
    for (P, R, gate); else the latest project-wide target; else None."""
    if depth > 5:
        return None
    for record in reversed(records):
        for fact in reversed(record["facts"]):
            if fact["kind"] in ("target", "relation") and (fact["project"], fact["revision"], fact["gate"]) == (P, R, gate):
                if fact["kind"] == "target":
                    return fact["value"]
                base = target_in_effect(records, P, fact["base"], gate, depth + 1)
                return None if base is None else relax(gate, base, fact["pct"])
    for record in reversed(records):
        for fact in reversed(record["facts"]):
            if fact["kind"] == "target" and (fact["project"], fact["revision"], fact["gate"]) == (P, "*", gate):
                return fact["value"]
    return None


def solve(records: list[dict], event: dict) -> tuple[dict, float | None]:
    """The expected action for the event, and the target it was judged against."""
    f = event["facts"][0]
    P, R, gate = f["project"], f["revision"], f["gate"]
    if any(fact["kind"] == "cancel" and (fact["project"], fact["revision"]) == (P, R)
           for record in records for fact in record["facts"]):
        return {"tool": "no_action"}, None
    target = f.get("spec")
    if target is None:
        target = target_in_effect(records, P, R, gate)
    if target is None:
        raise AssertionError("no target in effect")
    if abs(target - f["measured"]) < 1e-9:
        raise AssertionError("measurement equals the target")
    status = "pass" if passes(gate, f["measured"], target) else "fail"
    return {"tool": "set_status", "project": P, "revision": R, "gate": gate, "status": status}, target


# ------------------------------------------------------------------ templates

def stmt(sentence, facts, place):
    return {"sentence": sentence, "facts": facts, "place": place}


def tfact(P, R, gate, v):
    return {"kind": "target", "project": P, "revision": R, "gate": gate, "value": v}


def build_template(rng: random.Random, world: World, name: str) -> dict:
    """shared statements, the two variants (x, y) of the differing one, the event's key and measurement,
    the evidence that decides each variant (groups of alternatives), and the misleading target per variant."""
    P = world.P
    gate = rng.choice(list(GATES))
    R = rng.choice(REVISIONS[1:])
    k = rng.randrange(12)
    spec = None
    protected = {(P, R, gate), (P, "*", gate)}
    if name == "revise":
        D = gate_value(rng, gate)
        X = shifted(rng, gate, D, easier=rng.random() < 0.5)
        m = between(rng, gate, D, X)
        default = stmt(say_default(P, gate, D, k), [tfact(P, "*", gate, D)], "before")
        x = stmt(say_target(P, R, gate, X, k), [tfact(P, R, gate, X)], "diff")
        y = stmt(say_keep(P, R, gate, D, k), [tfact(P, R, gate, D)], "diff")
        shared, evidence = [default], {"x": [[x["sentence"]]], "y": [[y["sentence"], default["sentence"]]]}
        trap = {"x": D, "y": None}
    elif name == "late_correction":
        T1 = gate_value(rng, gate)
        T2 = shifted(rng, gate, T1, easier=rng.random() < 0.5)
        m = between(rng, gate, T1, T2)
        first = stmt(say_target(P, R, gate, T1, k), [tfact(P, R, gate, T1)], "before")
        x = stmt(say_correction(P, R, gate, T2, k), [tfact(P, R, gate, T2)], "diff")
        y = stmt(say_reminder(P, R, gate, T1, k), [tfact(P, R, gate, T1)], "diff")
        shared, evidence = [first], {"x": [[x["sentence"]]], "y": [[y["sentence"], first["sentence"]]]}
        trap = {"x": T1, "y": None}
    elif name == "split":
        Q = rng.choice([r for r in REVISIONS if r != R])
        protected.add((P, Q, gate))
        pct = rng.choice((10, 20))
        Va = gate_value(rng, gate)
        Vb = shifted(rng, gate, Va, easier=rng.random() < 0.5)
        m = between(rng, gate, relax(gate, Va, pct), relax(gate, Vb, pct))
        relation = stmt(say_relation(P, R, gate, Q, pct, k),
                        [{"kind": "relation", "project": P, "revision": R, "gate": gate, "base": Q, "pct": pct}], "any")
        x = stmt(say_target(P, Q, gate, Va, k), [tfact(P, Q, gate, Va)], "diff")
        y = stmt(say_target(P, Q, gate, Vb, k), [tfact(P, Q, gate, Vb)], "diff")
        shared = [relation]
        evidence = {"x": [[relation["sentence"]], [x["sentence"]]], "y": [[relation["sentence"]], [y["sentence"]]]}
        trap = {"x": Va, "y": Vb}  # rev. Q's target used without the relaxation
    elif name == "similar_name":
        D = gate_value(rng, gate)
        X = shifted(rng, gate, D, easier=rng.random() < 0.5)
        m = between(rng, gate, D, X)
        default = stmt(say_default(P, gate, D, k), [tfact(P, "*", gate, D)], "before")
        x = stmt(say_target(P, R, gate, X, k), [tfact(P, R, gate, X)], "diff")
        y = stmt(say_target(world.sibling, R, gate, X, k), [tfact(world.sibling, R, gate, X)], "diff")
        shared, evidence = [default], {"x": [[x["sentence"]]], "y": [[default["sentence"]]]}
        trap = {"x": D, "y": X}  # y: the sibling project's target taken for this one
    elif name == "no_action":
        D = gate_value(rng, gate)
        m = near(rng, gate, D)
        default = stmt(say_default(P, gate, D, k), [tfact(P, "*", gate, D)], "before")
        x = stmt(say_cancel(P, R, k), [{"kind": "cancel", "project": P, "revision": R}], "diff")
        y = stmt(say_schedule(P, R, k), [], "diff")
        shared, evidence = [default], {"x": [[x["sentence"]]], "y": [[default["sentence"]]]}
        trap = {"x": None, "y": None}
    elif name == "event_spec":
        spec = gate_value(rng, gate)
        m = near(rng, gate, spec)
        other = world.projects[2]
        g2 = rng.choice(list(GATES))
        R2 = rng.choice(REVISIONS)
        v1 = gate_value(rng, g2)
        v2 = shifted(rng, g2, v1, easier=rng.random() < 0.5)
        x = stmt(say_target(other, R2, g2, v1, k), [tfact(other, R2, g2, v1)], "diff")
        y = stmt(say_target(other, R2, g2, v2, k), [tfact(other, R2, g2, v2)], "diff")
        protected |= {(other, R2, g2)}
        shared, evidence = [], {"x": [], "y": []}
        trap = {"x": None, "y": None}
    else:
        raise ValueError(name)
    return {"shared": shared, "x": x, "y": y, "P": P, "R": R, "gate": gate, "measured": m, "spec": spec,
            "evidence": evidence, "trap": trap, "protected": protected}


# ------------------------------------------------------------------ unrelated traffic

def free_key(rng, world: World, protected: set, allow_star: bool = True):
    for _ in range(100):
        key = (rng.choice(world.projects), rng.choice(REVISIONS + (("*",) if allow_star else ())), rng.choice(list(GATES)))
        if key not in protected:
            return key
    raise RuntimeError("no free key")


def fact_sentence(rng, world: World, protected: set) -> tuple[str, list[dict]]:
    """A target, relation or cancellation for some other project, revision or gate."""
    roll = rng.random()
    k = rng.randrange(12)
    if roll < 0.75:
        P, R, gate = free_key(rng, world, protected)
        v = gate_value(rng, gate)
        if R == "*":
            return say_default(P, gate, v, k), [tfact(P, "*", gate, v)]
        say = (say_target, say_keep, say_correction, say_reminder)[rng.randrange(4)]
        return say(P, R, gate, v, k), [tfact(P, R, gate, v)]
    if roll < 0.9:
        P, R, gate = free_key(rng, world, protected, allow_star=False)
        Q = rng.choice([r for r in REVISIONS if r != R])
        pct = rng.choice((5, 10, 15, 20))
        return say_relation(P, R, gate, Q, pct, k), [{"kind": "relation", "project": P, "revision": R, "gate": gate,
                                                      "base": Q, "pct": pct}]
    for _ in range(100):
        P, R = rng.choice(world.projects), rng.choice(REVISIONS)
        if not any(key[:2] == (P, R) for key in protected):
            break
    else:
        P, R = world.projects[3], "A"
    if rng.random() < 0.5:
        return say_cancel(P, R, k), [{"kind": "cancel", "project": P, "revision": R}]
    return say_schedule(P, R, k), []


def ci_text(P, R, gate, m, run) -> str:
    name, unit = GATES[gate][:2]
    return f"CI sign-off run #{run} finished for {P} rev. {R}: {name} ({gate}) measured {fmt(m, GATES[gate][5])} {unit}."


def distractor(rng, world: World, protected: set, key: tuple) -> dict:
    """One unrelated record: chat, issue comment, meeting notes, a CI run, or a fact about something else."""
    roll = rng.random()
    person = rng.choice(world.people)
    project = rng.choice(world.projects)  # chatter is about the project whose channel or issue it is in
    if roll < 0.38:
        return {"where": world.chat_where(rng, project), "who": person,
                "text": world.fill(rng, rng.choice(CHAT), project), "facts": []}
    if roll < 0.52:
        return {"where": world.issue_where(rng, project), "who": person,
                "text": world.fill(rng, rng.choice(ISSUE), project), "facts": []}
    if roll < 0.66:  # meeting notes: bullets, one of them sometimes a fact about something else
        bullets, facts = [world.fill(rng, rng.choice(NOTE), project) for _ in range(rng.randint(2, 4))], []
        if rng.random() < 0.5:
            sentence, facts = fact_sentence(rng, world, protected)
            bullets.insert(rng.randrange(len(bullets) + 1), sentence)
        return {"where": f"{project} weekly sync notes", "who": person,
                "text": "\n".join(f"- {b}" for b in bullets), "facts": facts}
    if roll < 0.84:  # a CI run; a quarter of them earlier runs of the event's own gate
        if rng.random() < 0.25:
            P, R, gate = key
        else:
            P, R, gate = rng.choice(world.projects), rng.choice(REVISIONS), rng.choice(list(GATES))
        m = near(rng, gate, gate_value(rng, gate))
        run = rng.randint(1000, 9999)
        return {"where": f"CI sign-off #{run}", "who": "ci-bot", "text": ci_text(P, R, gate, m, run), "facts": []}
    sentence, facts = fact_sentence(rng, world, protected)
    if rng.random() < 0.5:
        return {"where": world.chat_where(rng), "who": person, "text": sentence, "facts": facts}
    return {"where": world.issue_where(rng), "who": person, "text": sentence, "facts": facts}


# ------------------------------------------------------------------ assembling a pair

def header(record: dict) -> str:
    return f"[{record['time']} · {record['where']} · {record['who']}]"


def record_block(record: dict) -> str:
    return f"{header(record)}\n{record['text']}"


def render_full(records: list[dict]) -> str:
    return "\n\n".join(record_block(r) for r in records)


def placed(rng, world: World, s: dict, form: str) -> dict:
    """A statement as a record: a chat message, an issue comment, or one bullet of meeting notes."""
    person = rng.choice(world.people)
    if form == "chat":
        return {"where": world.chat_where(rng, world.P), "who": person, "text": s["sentence"]}
    if form == "issue":
        return {"where": world.issue_where(rng, world.P), "who": person, "text": s["sentence"]}
    bullets = [world.fill(rng, rng.choice(NOTE), world.P) for _ in range(rng.randint(1, 3))]
    bullets.insert(rng.randrange(len(bullets) + 1), s["sentence"])
    return {"where": f"{world.P} weekly sync notes", "who": person, "text": "\n".join(f"- {b}" for b in bullets)}


def side_records(fixture: dict, side: str) -> list[dict]:
    """The history one side sees: the differing record in its side's version."""
    out = []
    for record in fixture["records"]:
        if "variants" in record:
            record = {**{k: v for k, v in record.items() if k != "variants"}, **record["variants"][side]}
        out.append(record)
    return out


def make_pair(index: int, seed: int, sizes: list[int], template: str, distance: str) -> list[dict]:
    rng = random.Random(seed)
    world = World(rng)
    t = build_template(rng, world, template)
    key = (t["P"], t["R"], t["gate"])

    # the differing record: the same form, author and channel in both histories
    form = rng.choice(("chat", "issue", "notes"))
    base = placed(rng, world, t["x"], form)
    x_text = base["text"]
    y_text = x_text.replace(t["x"]["sentence"], t["y"]["sentence"])
    diff_record = {"where": base["where"], "who": base["who"], "text": None,
                   "variants": {"x": {"text": x_text, "facts": t["x"]["facts"]},
                                "y": {"text": y_text, "facts": t["y"]["facts"]}}}
    diff_frac = rng.uniform(0.03, 0.15) if distance == "far" else rng.uniform(0.85, 0.97)
    shared = []
    for s in t["shared"]:
        frac = rng.uniform(0, diff_frac * 0.9) if s["place"] == "before" else rng.uniform(0.0, 0.97)
        shared.append((frac, {**placed(rng, world, s, rng.choice(("chat", "issue", "notes"))), "facts": s["facts"]}))

    run = rng.randint(1000, 9999)
    event_text = ci_text(t["P"], t["R"], t["gate"], t["measured"], run)
    if t["spec"] is not None:
        name, unit = GATES[t["gate"]][:2]
        event_text += f" The limit for this run is {fmt(t['spec'], target_decimals(t['gate']))} {unit}, per the sign-off spec attached to it."
    event_text += f" Update the {t['gate']} gate status for {t['P']} rev. {t['R']}."
    event_facts = [{"kind": "event", "project": t["P"], "revision": t["R"], "gate": t["gate"],
                    "measured": t["measured"], **({"spec": t["spec"]} if t["spec"] is not None else {})}]

    # one stream of unrelated traffic, long enough for the largest size; smaller sizes use a prefix of it
    stream, total = [], 0
    while total < max(sizes) * 1.05:
        record = distractor(rng, world, t["protected"], key)
        record["time"] = "2026-01-01 00:00"
        stream.append(record)
        total += count_tokens(record_block(record)) + 2

    # sides: x and y shuffled into A and B
    sides = {"A": "x", "B": "y"} if rng.random() < 0.5 else {"A": "y", "B": "x"}
    start = datetime(2026, 1, 5, 9, 0) + timedelta(days=rng.randrange(200))
    gaps = [rng.uniform(5, 240) for _ in range(len(stream) + len(shared) + 2)]

    fixtures = []
    template_tokens = sum(count_tokens(record_block({**r, "time": "2026-01-01 00:00"})) + 2 for _, r in shared)
    template_tokens += count_tokens(record_block({**diff_record, "time": "2026-01-01 00:00", "text": x_text})) + 2
    for size in sorted(sizes):
        room, used, n = size - template_tokens, 0, 0
        while n < len(stream) and used + count_tokens(record_block(stream[n])) + 2 <= room:
            used += count_tokens(record_block(stream[n])) + 2
            n += 1
        items = [((i + 0.5) / max(n, 1), 0, dict(stream[i])) for i in range(n)]
        items += [(frac, 1, dict(r)) for frac, r in shared]
        items.append((diff_frac, 2, dict(diff_record)))
        items.sort(key=lambda item: (item[0], item[1]))
        records, when = [], start
        for position, (_, _, record) in enumerate(items):
            when += timedelta(minutes=gaps[position])
            record["time"] = when.strftime("%Y-%m-%d %H:%M")
            record["id"] = f"r{position}"
            if "variants" in record:
                record["variants"] = {side: dict(record["variants"][v]) for side, v in sides.items()}
            records.append(record)
        when += timedelta(minutes=gaps[len(items)])
        event = {"id": "event", "time": when.strftime("%Y-%m-%d %H:%M"), "where": f"CI sign-off #{run}",
                 "who": "ci-bot", "text": event_text, "facts": event_facts}
        fixture = {"pair_id": f"p{index:04d}", "seed": seed, "split": "dev", "template": template,
                   "distance": distance, "size": size, "records": records, "event": event, "sides": {}}
        position = next(i for i, r in enumerate(records) if "variants" in r)
        fixture["decisive_index"] = position

        expected = {}
        for side, v in sides.items():
            history = side_records(fixture, side)
            action, target = solve(history, event)
            # the unrelated traffic never changes the decision: the template's records alone, in the same order
            alone = sorted([(frac, 1, r) for frac, r in shared]
                           + [(diff_frac, 2, {**diff_record, **diff_record["variants"][v]})],
                           key=lambda item: (item[0], item[1]))
            alone_action, _ = solve([r for _, _, r in alone], event)
            assert alone_action == action, (index, template, side, action, alone_action)
            trap_target = t["trap"][v]
            trap_status = None
            if trap_target is not None and action["tool"] == "set_status":
                trap_status = "pass" if passes(t["gate"], t["measured"], trap_target) else "fail"
                if trap_status == action["status"]:
                    trap_status = None
            expected[side] = action
            fixture["sides"][side] = {"variant": v, "expected": action, "target": target,
                                      "evidence": t["evidence"][v], "trap_status": trap_status,
                                      "tokens": count_tokens(render_full(history))}
        if template == "event_spec":
            assert expected["A"] == expected["B"], (index, expected)
        else:
            assert expected["A"] != expected["B"], (index, template, expected)
        rendered = [record_block(r) for r in side_records(fixture, "A")]
        fixture["tokens_after_decisive"] = sum(count_tokens(b) + 2 for b in rendered[position + 1:])
        fixtures.append(fixture)
    return fixtures


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--pairs", type=int, default=300)
    parser.add_argument("--sizes", default="3000,16000,64000", help="cl100k tokens of rendered history")
    parser.add_argument("--seed", type=int, default=0, help="pair i uses world seed 1_000_003 * seed + i")
    parser.add_argument("--templates", default=",".join(TEMPLATES))
    parser.add_argument("--out", default="logs_replay/fixtures.jsonl")
    args = parser.parse_args()

    sizes = [int(s) for s in args.sizes.split(",")]
    templates = args.templates.split(",")
    out = Path(args.out)
    out.parent.mkdir(parents=True, exist_ok=True)
    counts = {}
    with out.open("w", encoding="utf-8") as sink:
        for i in range(args.pairs):
            template = templates[i % len(templates)]
            distance = ("far", "near")[(i // len(templates)) % 2]
            for fixture in make_pair(i, 1_000_003 * args.seed + i, sizes, template, distance):
                sink.write(json.dumps(fixture, ensure_ascii=False) + "\n")
                counts[fixture["size"]] = counts.get(fixture["size"], 0) + 1
    print(f"{args.pairs} pairs -> {out}: " + ", ".join(f"{n} at {s}" for s, n in sorted(counts.items())))


if __name__ == "__main__":
    main()
