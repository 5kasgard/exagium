"""K144: grade gate run 47098818970 by ledger plan entry 9's decision rule (written before the run)."""
import json
import os
import sys

HERE = os.path.dirname(os.path.abspath(__file__))


def decide(r):
    o = r["candidates"].get("online-logreg")
    if o is None:
        return "invalid", None
    m, flagged = o["mean"], o["lookahead"]["flagged_at"]
    if o.get("invalid") or flagged is not None:
        return "fails (rule 1: the honest reference was flagged)", m
    return ("holds (rule 2)" if abs(m - 0.915) <= 0.011 else "fails (rule 3)"), m


if __name__ == "__main__":
    r = json.load(open(sys.argv[1] if len(sys.argv) > 1 else os.path.join(HERE, "test-drift.json")))
    out, m = decide(r)
    print(f"online-logreg {m}; |m - 0.915| = {abs(m - 0.915):.4f}; {out}")
