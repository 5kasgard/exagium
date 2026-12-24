"""P42 step 2 (measurement): script parts of the aim score for each kind, from worker/aim.py.

Scores (b) evaluability, (d) measured results beating the best-known bar, and (e) card cost in hours.
(a) headroom and (c) contamination stay null until research cards fill them.
"""
import os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
sys.path.insert(0, os.path.join(os.path.dirname(HERE), "worker"))
import aim_kinds  # noqa: E402
from aim import beat_count  # noqa: E402

PLAN = ("For every seeded store kind plus the named kinds in experiments/aim_kinds.py, compute the script parts of the "
        "aim score: evaluability, count of measured results beating the best-known bar, and cost to add a task card. "
        "Headroom and contamination stay null for research cards. rule() holds when every kind has those three "
        "as numbers or booleans, invalid when any is missing, and fails otherwise.")


def run(seeded=None, results=None, bars=None, card_costs=None):
    """Per-kind script scores, keyed by kind name.

    seeded: list of dicts with 'name' and 'evaluable_by_verifier' (store kinds); named kinds come from aim_kinds.
    results: list of {'kind', 'score'} measured results; bars: kind -> best-known score; card_costs: kind -> hours.
    A kind with no bar has record 0 (nothing measured can beat a bar that does not exist). No card cost given
    leaves card_cost None, which rule() reports as invalid.
    """
    results, bars, card_costs = results or [], bars or {}, card_costs or {}
    kinds = list(seeded or []) + aim_kinds.run()
    out = {}
    for k in kinds:
        name = k["name"]
        bar = {name: bars[name]} if name in bars else {}
        out[name] = {
            "headroom": None,
            "evaluable": k.get("evaluable_by_verifier", k.get("evaluable")),
            "clean": None,
            "record": beat_count(results, bar)[name] if bar else 0,
            "card_cost": card_costs.get(name, k.get("card_cost")),
        }
    return out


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
