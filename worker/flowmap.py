"""System interaction map from queue runs joined to ledger calls (queue S1-06, stdlib only)."""
from collections import Counter, defaultdict
import json, re, sys

FAILS = frozenset({"failed", "redo", "resplit", "reject"})
SKIP_OUTCOMES = frozenset({"claim"})
NO_CALLS = ("drain-script", "pr-sync", "experiment-dispatch")   # record events, make no model calls: never a call's owner
ACCT = ("ledger_rows", "duplicate_rows", "attributed", "shared", "unmatched", "usage_unknown",
        "shared_tokens_known", "unmatched_tokens_known")
def event_run_id(worker):
    m = re.search(r"run(\d+)$", str(worker or "")) or re.search(r"[a-zA-Z]-(\d+)$", str(worker or ""))
    return m.group(1) if m else None
def call_run_id(run_val):
    s = str(run_val or "")
    tail = s.rsplit("-", 1)[-1] if "-" in s else ""
    return tail if tail.isdigit() else None
def known_tokens(row):
    """Tokens one call reported, or None when it reported none: unknown is never zero (GPT #291)."""
    u = row.get("usage") if isinstance(row.get("usage"), dict) else {}
    def num(*keys):   # the first key that holds a number (a bool is not one)
        return next((u[k] for k in keys if isinstance(u.get(k), (int, float)) and not isinstance(u.get(k), bool)), None)
    if num("total_tokens") is not None:
        return int(num("total_tokens"))
    parts = [num("prompt_tokens", "input_tokens"), num("completion_tokens", "output_tokens")]
    return None if parts == [None, None] else int(sum(x or 0 for x in parts))
def call_tokens(row):   # old callers (provenance, audits) expect an int
    return known_tokens(row) or 0
def build(queue, calls):
    """A run id that more than one item names (a tier or generator run) is shared: its calls go to a shared bucket, never
    to each item (GPT #291: two items on one run counted its 2 calls twice). ledger_rows = attributed + shared + unmatched."""
    transitions, loops, per_item, owners = Counter(), [], {}, defaultdict(set)
    items = (queue or {}).get("items") or []
    for item in items:
        for r in item.get("runs") or []:
            if not str(r.get("worker")).startswith(NO_CALLS):
                owners[event_run_id(r.get("worker"))].add(item["id"])
    by_item, acct = defaultdict(list), Counter(dict.fromkeys(ACCT, 0))
    acct["duplicate_rows"] = len(calls or []) - len({json.dumps(c, sort_keys=True) for c in calls or []})   # kept, counted
    for row in calls or []:
        rid = call_run_id(row.get("run"))
        who = owners.get(rid, ()) if rid else ()
        acct["ledger_rows"] += 1
        acct["usage_unknown"] += known_tokens(row) is None
        if len(who) == 1:
            acct["attributed"] += 1
            by_item[next(iter(who))].append(row)
        else:
            acct["shared" if who else "unmatched"] += 1
            acct["shared_tokens_known" if who else "unmatched_tokens_known"] += known_tokens(row) or 0
    for item in items:
        iid, runs = item["id"], item.get("runs") or []
        outs = [r.get("outcome") for r in runs if r.get("outcome") and r.get("outcome") not in SKIP_OUTCOMES]
        for a, b in zip(outs, outs[1:]):
            transitions[(a, b)] += 1
        if any(a == b and a in FAILS for a, b in zip(outs, outs[1:])):
            loops.append(iid)
        mine = by_item[iid]
        per_item[iid] = {"attempts": len(outs), "calls": len(mine), "tokens": sum(known_tokens(c) or 0 for c in mine),
                         "tokens_unknown_calls": sum(known_tokens(c) is None for c in mine)}
    return {"transitions": transitions, "loops": loops, "per_item": per_item, "accounting": dict(acct)}
def _is_drained(it):
    ends = [r for r in (it.get("runs") or []) if r.get("to") == "done" or r.get("outcome") in ("merged", "solved", "confirm", "decide_done")]
    return bool(ends and (str(ends[-1].get("worker") or "").startswith("drain-script") or "closed by rule:" in str(ends[-1].get("result") or ends[-1].get("reason") or "").lower()))
def summary(queue, calls):
    res, items = build(queue, calls), (queue or {}).get("items") or []
    done_items = [it for it in items if it.get("status") == "done"]
    drained = sum(1 for it in done_items if _is_drained(it))
    finished = len(done_items) - drained
    acct, fin = res["accounting"], [it["id"] for it in done_items if not _is_drained(it)]
    joined, on_fin = sum(v["calls"] for v in res["per_item"].values()), sum(res["per_item"][i]["calls"] for i in fin)
    return {"top_transitions": [[f"{a}->{b}", n] for (a, b), n in res["transitions"].most_common(10)],
            "loop_count": len(res["loops"]), "items": len(res["per_item"]),
            "finished_items": finished, "drained_items": drained, "raw_done_items": len(done_items),
            "joined_calls": joined, "calls_per_finished_item": round(on_fin / finished, 2) if finished else None,
            "ledger_rows": acct["ledger_rows"], "shared_calls": acct["shared"], "unmatched_calls": acct["unmatched"],
            "usage_unknown_calls": acct["usage_unknown"]}
def _row(line):
    try:
        return json.loads(line) if line.strip() else None
    except ValueError:
        return None
def main(queue_path, calls_path):
    with open(queue_path, encoding="utf-8") as fq, open(calls_path, encoding="utf-8") as fc:
        q, calls = json.load(fq), [c for c in map(_row, fc) if c is not None]
    print(json.dumps(summary(q, calls), separators=(",", ":")))
    return 0
if __name__ == "__main__":
    raise SystemExit(main(sys.argv[1], sys.argv[2]))
