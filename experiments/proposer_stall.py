"""Proposer stall (K343): does the proposer keep finding front hits over its last proposals? Pure blocks() plus a stub rule."""
import glob, json, os, sys

HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, os.path.join(HERE, "..", "runner", "proposals"))
import judge  # noqa: E402

PLAN = ("Measures the proposer's front hits and valid share per 500-proposal block, over the last 3,000+ proposals. "
        "Pass rule: no 500-proposal block in that window has zero front hits (a front hit is a proposal that enters "
        "the accuracy-cost front or beats the fixed bar, as judge.py counts them). Until the rule is written the verdict is invalid.")
RESULTS = os.path.join(HERE, "..", "runner", "proposals", "results")


def blocks(results, size=500):
    """Per block, in run order: {n, valid, hits}. hits counts proposals on the front (judge.front over all results) or beating the bar."""
    fr = judge.front(results)
    out = []
    for i in range(0, len(results), size):
        b = results[i:i + size]
        out.append({"n": len(b), "valid": sum(1 for r in b if r.get("valid")),
                    "hits": sum(1 for r in b if r.get("name") in fr or r.get("beats_bar"))})
    return out


def run():
    paths = sorted(glob.glob(os.path.join(RESULTS, "*", "result.json")))
    results = [json.load(open(p)) for p in paths]
    return {"blocks": blocks(results)}


def rule(r):
    return {"verdict": "invalid", "why": "not yet implemented"}
