"""Q86 step 1: the parked items with no run record, each with the reason its own record gives, or 'unknown'."""
import json, os

PLAN = ("Measure: list every item in the queue whose status is parked and that has no run record. For each, decide its "
        "reason from fields its own record holds (a wake condition, a deferred-until parked_reason, a split_from link, "
        "an owner note or hold, or filed_by owner), using exact field checks and no keyword matching on text. An item "
        "the record cannot settle is 'unknown' and is listed by id. Rule, fixed before the run: holds if decided plus "
        "unknown equals the total and no id is counted twice; fails otherwise; invalid when no queue file is readable.")

HERE = os.path.dirname(os.path.abspath(__file__))
ROOT = os.path.dirname(HERE)
CANDIDATES = [os.path.join(ROOT, p) for p in ("queue.json", "audit/queue.json", "worker/queue.json")]


def reason(i):
    """The reason the item's own record gives for being parked with no run, or None."""
    if i.get("wake") is not None:
        return "wake"
    if str(i.get("parked_reason") or "").startswith("deferred-until"):
        return "deferred"
    if i.get("split_from"):
        return "split child"
    if i.get("owner_note") or i.get("owner_hold") or i.get("filed_by") == "owner":
        return "owner"
    return None


def run():
    for p in CANDIDATES:
        try:
            with open(p, encoding="utf-8") as fh:
                q = json.load(fh)
        except (OSError, ValueError):
            continue
        items = [i for i in q.get("items", []) if i.get("status") == "parked" and not i.get("runs")]
        decided, unknown = {}, []
        for i in items:
            r = reason(i)
            if r:
                decided[i["id"]] = r
            else:
                unknown.append(i["id"])
        return {"decided": decided, "unknown": unknown, "total": len(items)}
    return {"error": "no queue file readable", "decided": {}, "unknown": [], "total": 0}


def rule(r):
    if "error" in r or not isinstance(r.get("decided"), dict) or not isinstance(r.get("unknown"), list):
        return {"verdict": "invalid", "why": str(r.get("error", "no result"))}
    n = len(r["decided"]) + len(r["unknown"])
    if n != r.get("total") or set(r["decided"]) & set(r["unknown"]) or len(set(r["unknown"])) != len(r["unknown"]):
        return {"verdict": "fails", "why": f"{n} decided+unknown of {r.get('total')} total"}
    return {"verdict": "holds", "why": f"{len(r['decided'])} decided, {len(r['unknown'])} unknown: "
                                       f"{' '.join(sorted(r['unknown']))}"}
