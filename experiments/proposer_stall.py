"""Proposer stall (queue K343): front hits and valid share per 500-proposal block, over the proposer's recent runs."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runner", "proposals"))
import judge  # noqa: E402

PLAN = ("Measured: for each block of 500 proposals in run order, over the last 3,000+ proposals, the share that are valid "
        "and the front hits (proposals on the accuracy-cost front, or beating the fixed best-known bar, as judge.py counts "
        "them). Pass rule in words: the proposer has not stalled if every block in the window has at least one front hit; "
        "a stall is a block with none. Until the rule is implemented it returns invalid.")


def blocks(results, size=500):
    """Per block, in run order: {n, valid, hits}. hits counts proposals that entered the front or beat the bar."""
    front = judge.front(results)
    out = []
    for i in range(0, len(results), size):
        b = results[i:i + size]
        out.append({"n": len(b),
                    "valid": sum(1 for r in b if r.get("valid")),
                    "hits": sum(1 for r in b if r.get("name") in front or r.get("beats_bar"))})
    return out


def run():
    # the same loader judge.py's board() uses: every DIR/*/result.json, in sorted (run) order
    d = os.environ.get("PROPOSALS_DIR", os.path.join(HERE, "..", "runner", "results"))
    results = [json.load(open(p)) for p in sorted(glob.glob(os.path.join(d, "*", "result.json")))]
    return {"blocks": blocks(results)}


def rule(r):
    return {"verdict": "invalid", "why": "not yet implemented"}
