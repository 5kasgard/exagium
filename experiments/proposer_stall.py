"""Proposer stall experiment: reads per-proposal records {valid: bool, hit: bool} in run order,
where hit means the proposal entered the front or beat the fixed bar as runner/proposals/judge.py counts them.
It tells chance, validity collapse, exhaustion and a harder front apart."""
import os, json

PLAN = ("This experiment reads per-proposal records {valid: bool, hit: bool} in run order, "
        "where hit means the proposal entered the front or beat the fixed bar as "
        "runner/proposals/judge.py counts them. It tells chance, validity collapse, exhaustion "
        "and a harder front apart.")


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
        here = os.path.dirname(os.path.abspath(__file__))
        root = os.path.dirname(os.path.dirname(here))
        path = os.path.join(root, "runner", "proposals", "scored-records.json")
        if not os.path.exists(path):
            return {"verdict": "invalid", "why": "no scored records", "n": 0}
        with open(path) as f:
            results = json.load(f)
    b = blocks(results, 500)
    return {"blocks": b, "n": len(results), "rule": rule(b)}


def rule(blocks):
    if not blocks:
        return {"verdict": "invalid", "why": "no blocks"}
    valid_counts = [b["valid"] for b in blocks]
    if any(v > 0 for v in valid_counts[:-1]) and valid_counts[-1] == 0:
        return {"verdict": "fails", "why": "validity collapse"}
    total_valid = sum(valid_counts)
    total_hits = sum(b["hits"] for b in blocks)
    if total_valid == 0:
        return {"verdict": "invalid", "why": "no valid proposals"}
    overall_rate = total_hits / total_valid
    if blocks[-1]["hits"] == 0 and overall_rate > 0:
        return {"verdict": "fails", "why": "exhaustion"}
    rates = []
    for b in blocks:
        if b["valid"] > 0:
            rates.append(b["hits"] / b["valid"])
        else:
            rates.append(0)
    if rates[0] > 0 and rates[-1] < rates[0] / 2:
        return {"verdict": "fails", "why": "harder front"}
    return {"verdict": "holds", "why": "consistent with chance"}
