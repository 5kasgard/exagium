"""System interaction map from queue runs joined to ledger calls (queue S1-06, stdlib only)."""
from collections import Counter, defaultdict
import json, re, sys

FAILS = frozenset({"failed", "redo", "resplit", "reject"})
SKIP_OUTCOMES = frozenset({"claim"})
def event_run_id(worker):
    m = re.search(r"run(\d+)$", str(worker or "")) or re.search(r"[a-zA-Z]-(\d+)$", str(worker or ""))
    return m.group(1) if m else None
def call_run_id(run_val):
    s = str(run_val or "")
    tail = s.rsplit("-", 1)[-1] if "-" in s else ""
    return tail if tail.isdigit() else None
def call_tokens(row):
    u = row.get("usage")
    if not isinstance(u, dict):
        return 0
    tot = u.get("total_tokens")
    if isinstance(tot, (int, float)) and not isinstance(tot, bool):
        return int(tot)
    p = u.get("prompt_tokens") if u.get("prompt_tokens") is not None else u.get("input_tokens")
    c = u.get("completion_tokens") if u.get("completion_tokens") is not None else u.get("output_tokens")
    return int(p or 0) + int(c or 0)
def build(queue, calls):
    by_rid = defaultdict(list)
    for row in calls or []:
        rid = call_run_id(row.get("run"))
        if rid:
            by_rid[rid].append(row)
    transitions, loops, per_item = Counter(), [], {}
    for item in (queue or {}).get("items") or []:
        iid, runs = item["id"], item.get("runs") or []
        outs = [r.get("outcome") for r in runs if r.get("outcome") and r.get("outcome") not in SKIP_OUTCOMES]
        for a, b in zip(outs, outs[1:]):
            transitions[(a, b)] += 1
        if any(a == b and a in FAILS for a, b in zip(outs, outs[1:])):
            loops.append(iid)
        rids = {rid for rid in (event_run_id(r.get("worker")) for r in runs) if rid}
        per_item[iid] = {"attempts": len(outs), "calls": sum(len(by_rid[r]) for r in rids),
                         "tokens": sum(call_tokens(c) for r in rids for c in by_rid[r])}
    return {"transitions": transitions, "loops": loops, "per_item": per_item}
def _is_drained(it):
    ends = [r for r in (it.get("runs") or []) if r.get("to") == "done" or r.get("outcome") in ("merged", "solved", "confirm", "decide_done")]
    return bool(ends and (str(ends[-1].get("worker") or "").startswith("drain-script") or "closed by rule:" in str(ends[-1].get("result") or ends[-1].get("reason") or "").lower()))
def summary(queue, calls):
    res, items = build(queue, calls), (queue or {}).get("items") or []
    done_items = [it for it in items if it.get("status") == "done"]
    drained = sum(1 for it in done_items if _is_drained(it))
    finished = len(done_items) - drained
    joined = sum(v["calls"] for v in res["per_item"].values())
    return {"top_transitions": [[f"{a}->{b}", n] for (a, b), n in res["transitions"].most_common(10)],
            "loop_count": len(res["loops"]), "items": len(res["per_item"]),
            "finished_items": finished, "drained_items": drained, "raw_done_items": len(done_items),
            "joined_calls": joined, "calls_per_finished_item": round(joined / finished, 2) if finished else None}
def main(queue_path, calls_path):
    with open(queue_path, encoding="utf-8") as fq:
        q = json.load(fq)
    calls = []
    with open(calls_path, encoding="utf-8") as fc:
        for line in fc:
            if line.strip():
                try:
                    calls.append(json.loads(line))
                except ValueError:
                    pass
    print(json.dumps(summary(q, calls), separators=(",", ":")))
    return 0
if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
