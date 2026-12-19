"""Proposer stall experiment: reads per-proposal records in run order and blocks them."""
PLAN = (
    "This experiment reads per-proposal records {valid: bool, hit: bool} in run order, "
    "where hit means the proposal entered the front or beat the fixed bar as "
    "runner/proposals/judge.py counts them (front means no other valid proposal on the same "
    "task at least as accurate within 1 SE and cheaper in whole-run Ir/item; beats_bar means "
    "valid and over the task's best known baseline by more than 2 paired SE). "
    "It cuts the run-order list into consecutive blocks and reports per-block counts, "
    "which together tell chance, validity collapse, exhaustion and a harder front apart."
)


def blocks(results, size=500):
    """Cut results into consecutive blocks of `size`; return per block {n, valid, hits}."""
    out = []
    for i in range(0, len(results), size):
        chunk = results[i:i + size]
        n = len(chunk)
        valid = sum(1 for r in chunk if r.get("valid"))
        hits = sum(1 for r in chunk if r.get("hit"))
        out.append({"n": n, "valid": valid, "hits": hits})
    return out


def run(results=None):
    return {"blocks": blocks(results or [])}


def rule(r):
    return {"verdict": "invalid", "why": "not implemented"}
