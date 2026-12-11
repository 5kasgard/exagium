"""Interaction map from the queue's own record. Pure: build(queue, calls)."""
import json, re, sys
from collections import Counter

FAIL = {"failed", "redo", "resplit", "reject"}


def _event_rid(s):
    m = re.findall(r"(?:run|-)(\d+)", str(s or ""))
    return m[-1] if m else None


def _ledger_rid(s):
    m = re.search(r"(\d+)$", str(s or "").rsplit("-", 1)[-1])
    return m.group(1) if m else None


def _tokens(c):
    t = c.get("tokens") or 0
    if isinstance(t, dict):
        return sum(v for v in t.values() if isinstance(v, (int, float)))
    return t if isinstance(t, int) else 0


def build(queue, calls):
    items = queue.get("items", [])
    by_run = {}
    for c in calls:
        rid = _ledger_rid(c.get("run", c.get("run_id")))
        if rid:
            by_run.setdefault(rid, []).append(c)
    transitions, loops, per_item = Counter(), [], {}
    for i in items:
        runs = i.get("runs") or []
        outs = [str(r.get("outcome") or "unknown") for r in runs]
        transitions.update(zip(outs, outs[1:]))
        if any(a == b and a in FAIL for a, b in zip(outs, outs[1:])):
            loops.append(i["id"])
        rids = {rid for rid in (_event_rid(r.get("worker", r.get("worker_id"))) for r in runs) if rid}
        rows = [c for rid in rids for c in by_run.get(rid, [])]
        per_item[i["id"]] = {"attempts": len(runs), "calls": len(rows),
                             "tokens": sum(_tokens(c) for c in rows)}
    return {"transitions": transitions, "loops": loops, "per_item": per_item}


def main(queue_path, calls_path):
    queue = json.load(open(queue_path))
    with open(calls_path) as f:
        calls = [json.loads(line) for line in f if line.strip()]
    out = build(queue, calls)
    top = [[list(k), v] for k, v in out["transitions"].most_common(10)]
    done = {i["id"] for i in queue.get("items", []) if i.get("status") == "done"}
    print(json.dumps({"transitions": top, "loops": len(out["loops"]),
                      "calls": {k: v["calls"] for k, v in out["per_item"].items() if k in done}},
                     sort_keys=True, separators=(",", ":")))


if __name__ == "__main__":
    main(sys.argv[1], sys.argv[2])
