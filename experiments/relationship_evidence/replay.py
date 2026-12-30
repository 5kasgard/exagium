"""Retrospective, read-only comparison on a pinned queue file; never calls models or writes queue."""
import argparse
from collections import Counter
import json
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from worker import split as S  # noqa: E402


def replay(q):
    by = {i["id"]: i for i in q["items"]}
    grid, states, absent = Counter(), Counter(), Counter()
    reversals = []
    for run in q["items"]:
        if not (run.get("origin") == "generated" and run.get("experiment") and run.get("split_from")):
            continue
        states[run.get("status")] += 1
        blockers = run.get("blocked_by") or []
        source = by.get(blockers[0], {}) if blockers else {}
        status = source.get("status")
        old = "reject" if status == "parked" else "accept" if status and status != "proposed" else "abstain"
        decision = S.paired_gate(q, dict(run, status="proposed"))
        new = decision[0] if decision else "abstain"
        grid[f"{old}->{new}"] += 1
        if new == "abstain":
            code = source.get("code") or {}
            gates = [e for e in source.get("runs", []) if isinstance(e, dict) and e.get("outcome") in ("accept", "reject")]
            # Diagnostic precedence only, not a new gate policy.
            if code.get("experiment") != run["experiment"].get("name"):
                why = "missing_or_mismatched_code_experiment"
            elif len(gates) != 1 or gates[0].get("from") != "proposed" or not str(gates[0].get("worker", "")).startswith("generator-run"):
                why = "missing_structured_gate"
            else:
                why = "other_history_or_pair_condition"
            absent[why] += 1
        elif old != new:
            reversals.append({"run": run["id"], "source": source["id"], "old": old,
                              "derived": new, "refs": decision[2]})
    return {"pairs": sum(grid.values()), "run_statuses": dict(states),
            "counterfactual": dict(grid), "abstention_first_diagnostic": dict(absent), "reversals": reversals}


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("queue", type=Path)
    args = p.parse_args()
    print(json.dumps(replay(json.loads(args.queue.read_text())), indent=2))
