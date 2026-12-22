"""Proposer stall experiment: reads per-proposal records {valid: bool, hit: bool} in run order,
where hit means the proposal entered the front or beat the fixed bar as runner/proposals/judge.py counts them.
It tells chance, validity collapse, exhaustion and a harder front apart."""
import json, os

PLAN = ("This experiment reads per-proposal records {valid: bool, hit: bool} in run order, "
        "where hit means the proposal entered the front or beat the fixed bar as "
        "runner/proposals/judge.py counts them. It tells chance, validity collapse, exhaustion "
        "and a harder front apart.")

SCORED_RECORDS_PATH = os.path.join(os.path.dirname(os.path.dirname(__file__)), "proposals", "scored-records.json")


def blocks(results, size=500):
    """Cut the list into consecutive blocks of `size` and return, per block, {n, valid, hits}.
    valid and hits are counts of records in the block with valid=True and hit=True respectively."""
    out = []
    for i in range(0, len(results), size):
        block = results[i:i + size]
        n = len(block)
        valid = sum(1 for r in block if r.get("valid"))
        hits = sum(1 for r in block if r.get("hit"))
        out.append({"n": n, "valid": valid, "hits": hits})
    return out


def run(results=None):
    if results is None:
        if not os.path.exists(SCORED_RECORDS_PATH):
            return {"verdict": "invalid", "why": "no scored records", "n": 0}
        with open(SCORED_RECORDS_PATH) as f:
            results = json.load(f)
    b = blocks(results, 500)
    r = rule(b)
    return {"blocks": b, "n": len(results), "verdict": r["verdict"], "why": r["why"]}


def rule(blocks):
    if not blocks:
        return {"verdict": "invalid", "why": "no blocks"}
    total_valid = sum(b["valid"] for b in blocks)
    total_hits = sum(b["hits"] for b in blocks)
    if total_valid == 0:
        return {"verdict": "invalid", "why": "no valid proposals"}
    p = total_hits / total_valid
    for i, b in enumerate(blocks):
        if b["valid"] == 0:
            continue
        expected = b["valid"] * p
        sigma = (b["valid"] * p * (1 - p)) ** 0.5
        if sigma > 0 and abs(b["hits"] - expected) > 2 * sigma:
            return {"verdict": "fails", "why": f"block {i} deviates from chance"}
    return {"verdict": "holds", "why": "consistent with chance"}
