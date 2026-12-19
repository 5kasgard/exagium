"""Proposer stall experiment: reads per-proposal records {valid: bool, hit: bool} in run order,
where hit means the proposal entered the front or beat the fixed bar as runner/proposals/judge.py counts them.
It tells chance, validity collapse, exhaustion and a harder front apart."""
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
    return {"blocks": blocks(results or [])}


def rule(r):
    return {"verdict": "invalid", "why": "not implemented"}
