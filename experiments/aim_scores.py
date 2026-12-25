"""P42 step 2 (measurement): script parts of the aim score for each kind.

Scores (b) evaluability, (d) measured results beating the best-known bar, and (e) card cost in hours.
(a) headroom and (c) contamination stay null until research cards fill them.

Inputs, as P42 step 1 fixed them on 2026-12-04 (audit/notes/2026-12-03/aim-scores.md on pilot/lgn-20261115, commit
NOTE_COMMIT): the 68 kinds of its G1 table (60 seeds of store/seeds.json + 8 named), with G1 pass/fail as evaluability
(a judgement by checker type, not a measured run); c_card = one median over the tasks/ cards of the hours from a card's first
to its last commit, read from SNAPSHOT: main's last first-parent commit before the note's commit. The card list, every
card's history (that commit's ancestry) and store/seeds.json all come from that one commit, so nothing committed later,
deleted, moved or backdated can change them (GPT's review of #797, Forge Mail #236). It has exactly the 7 cards the note
names as its G1 controls. The proxy measures elapsed commit span, not effort: later maintenance and a shared bulk import
(adult, optdigits, text) are in it, so no ranking rests on it alone. The 12 kinds of aim_kinds.py are kept as a separate exploratory cohort.
Run 49987520183 (2026-12-17) called run() with no inputs at all: 12 kinds, no card cost, record 0 by default.
Missing is kept apart from zero (GPT's review, Forge Mail #206): no bar on record leaves record None, not 0, and no
git history leaves card_cost None.
"""
import os, re, statistics, subprocess, sys

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(ROOT, "worker"))
import aim_kinds  # noqa: E402
from aim import beat_count  # noqa: E402

PLAN = ("For the 68 kinds that P42 step 1 fixed on 2026-12-04 (60 store seeds + 8 named; its G1 table, read at a pinned "
        "commit) plus aim_kinds.py's 12 as a separate exploratory cohort, compute the script parts of the aim score: "
        "evaluability (the G1 judgement), count of measured results beating the best-known bar (None while no bar is "
        "on record), and cost to add a task card (median first-to-last-commit hours of the tasks/ cards at a pinned main "
        "commit from just before the rule was fixed). "
        "Headroom and contamination stay null for research cards. rule() holds when every kind has those three "
        "as numbers or booleans, invalid when any is missing, and fails otherwise.")

NOTE_PATH = "audit/notes/2026-12-03/aim-scores.md"
NOTE_COMMIT = "8124d5a01c59e352e5d99f5a4e601dbe54df6785"   # the note's only commit; the table as fixed before scoring
EXTRAS = 8
SNAPSHOT = "3b3d1fa83297f0605b7ddac5d5520586e0a80ebf"   # main at 2026-12-04T08:42:33Z, before the note (08:47:41Z)


def _git(*args, cwd=ROOT):
    return subprocess.run(["git", *args], capture_output=True, text=True, cwd=cwd, check=True).stdout


def g1_table(text):
    """The note's G1 table as {kind id: True (pass) | False (fail)}; raises if a row is not pass or fail."""
    rows = {}
    for line in text.splitlines():
        m = re.match(r"\|\s*((?:hf|openml|extra):[^|]+?)\s*\|\s*(\w+)\s*\|", line)
        if m:
            kind, g1 = m.group(1), m.group(2)
            if g1 not in ("pass", "fail") or kind in rows:
                raise ValueError(f"G1 row {kind!r}: {g1!r}")
            rows[kind] = g1 == "pass"
    return rows


def frozen_kinds(seed_ids, table):
    """Check the table against the seeds (every seed once, nothing else but EXTRAS 'extra:' kinds) and return it."""
    extra = sorted(k for k in table if k not in seed_ids)
    missing = sorted(set(seed_ids) - set(table))
    if missing or len(extra) != EXTRAS or not all(k.startswith("extra:") for k in extra):
        raise ValueError(f"G1 table does not match store/seeds.json: missing {missing[:5]}, extra {extra}")
    return table


def card_hours(cards, log):
    """Hours from first to last commit per card; log(card) gives its commit times as datetimes (empty: no history)."""
    out = {}
    for c in cards:
        times = log(c)
        out[c] = round((max(times) - min(times)).total_seconds() / 3600, 2) if times else None
    return out


def card_snapshot(ref, git=_git):
    """c_card at a fixed commit: ({card: hours}, median or None, n). Cards are the folders under tasks/ in ref's tree,
    each card's times come from ref's own ancestry, so commits after ref cannot change the answer. git log's default
    history simplification is part of the measure: --full-history would count merge fb6d24bd and give 73.18 h, not 25.61."""
    from datetime import datetime
    cards = [p.split("/")[1] for p in git("ls-tree", "-d", "--name-only", ref, "tasks/").split()]
    spans = card_hours(sorted(c for c in cards if not c.startswith("__")),
                       lambda c: [datetime.fromisoformat(t) for t in git("log", "--format=%cI", ref, "--", f"tasks/{c}/").split()])
    known = [h for h in spans.values() if h is not None]
    return spans, (round(statistics.median(known), 2) if known else None), len(known)


def score(kinds, card_cost, results=(), bars=None, card_n=0, ref=None, spans=None):
    """Per-kind script scores. kinds: [{'name', 'evaluable', 'cohort'}]; card_cost: hours or None (no data), the
    median over card_n cards.
    A kind with no bar has record None: nothing to compare with is not a measured zero."""
    bars = bars or {}
    out = {}
    for k in kinds:
        name = k["name"]
        if name in out:   # a later cohort must never overwrite a frozen kind
            raise ValueError(f"kind {name!r} appears twice")
        out[name] = {
            "cohort": k["cohort"],
            "headroom": None,
            "evaluable": k["evaluable"],
            "clean": None,
            "record": beat_count(list(results), {name: bars[name]})[name] if name in bars else None,
            "card_cost": card_cost,
            "card_cost_n": card_n,
            "card_cost_ref": ref,
            "card_spans_h": spans,
        }
    return out


def run():
    import json
    seeds = [p["id"] for p in json.loads(_git("show", f"{SNAPSHOT}:store/seeds.json"))["problems"]]
    table = frozen_kinds(seeds, g1_table(_git("show", f"{NOTE_COMMIT}:{NOTE_PATH}")))
    kinds = [{"name": k, "evaluable": v, "cohort": "p42_frozen"} for k, v in table.items()]
    kinds += [{"name": k["name"], "evaluable": k["evaluable_by_verifier"], "cohort": "exploratory"} for k in aim_kinds.run()]
    spans, cost, n = None, None, 0
    if _git("rev-parse", "--is-shallow-repository").strip() != "true":   # a shallow clone cuts first commits: no data
        spans, cost, n = card_snapshot(SNAPSHOT)
    # No machine-readable best-known bars exist yet (headroom research cards are prose), so record stays None.
    return score(kinds, cost, card_n=n, ref=SNAPSHOT, spans=spans)


def _num(x):
    return isinstance(x, (int, float, bool))


def rule(result):
    """'holds' when every kind has evaluable, record and card_cost as numbers/booleans and headroom/clean
    are null or numbers in [0, 1]; 'invalid' when any kind lacks evaluable, record or card_cost; 'fails' otherwise.
    The conditions are unchanged since 2026-12-17; until 2026-12-22 it returned the bare word, which run_one.py refuses
    (run 49987520183), so the reason below was never on record."""
    if not isinstance(result, dict) or not result:
        return {"verdict": "invalid", "why": "no kinds scored"}
    for f in ("evaluable", "record", "card_cost"):
        lack = [n for n, v in result.items() if not _num(v.get(f))]
        if lack:
            return {"verdict": "invalid", "why": f"{len(lack)} of {len(result)} kinds have no {f} (first: {lack[0]})"}
    for n, v in result.items():
        for f in ("headroom", "clean"):
            x = v.get(f)
            if x is not None and not (_num(x) and 0 <= x <= 1):
                return {"verdict": "fails", "why": f"{n}: {f} is {x!r}, not null or a number in [0, 1]"}
    return {"verdict": "holds", "why": f"all {len(result)} kinds have evaluable, record and card_cost"}
