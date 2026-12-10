"""K216: 20-item sample for the redo-loop arm test (measurement, no model calls)."""
import json, os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
QUEUE = os.path.join(ROOT, "queue.json")
PLAN = ("Select code and experiment items whose review verdict is reject and whose rejection date "
        "falls between 2026-11-26 and 2026-12-10 inclusive, sorted by item id, take first 20. "
        "Record whether each item's `next` already carries a reviewer reason.")

def _records():
    with open(QUEUE) as f:
        data = json.load(f)
    return data["records"] if isinstance(data, dict) else data

def run():
    recs = _records()
    lo, hi = "2026-11-26", "2026-12-10"
    picked = []
    for r in recs:
        if r.get("kind") not in ("code", "experiment"):
            continue
        rev = r.get("review") or {}
        if rev.get("verdict") != "reject":
            continue
        at = rev.get("at") or rev.get("date") or r.get("rejected_at") or ""
        if not (lo <= at[:10] <= hi):
            continue
        picked.append(r)
    picked.sort(key=lambda r: r.get("id", ""))
    picked = picked[:20]
    ids = [r.get("id") for r in picked]
    with_reason = sum(1 for r in picked if (r.get("next") or "").strip())
    return {"ids": ids, "count": len(ids), "with_reason": with_reason}

def rule(result):
    n = result.get("count", 0)
    wr = result.get("with_reason", 0)
    if n < 20:
        return {"verdict": "invalid", "why": f"only {n} items selected (need 20)"}
    if n == 20 and wr == 20:
        return {"verdict": "holds", "why": "20 items selected and all carry a reviewer reason in `next`"}
    return {"verdict": "fails", "why": f"{n} items selected but only {wr} carry a reviewer reason in `next`"}
