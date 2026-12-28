"""Read-only counterfactual query of existing queue admission, not a scheduler.

    python3 -I worker/admission_probe.py BEFORE.json AFTER.json ITEM --as-of 2026-12-27T20:00:00+00:00

Snapshots and the comparison question come from the caller. Nothing applies
the alternative; ready() and classify_closure() retain their existing meanings.
Input snapshots must be queue-shaped and are not authenticated. An inherited
closure label, including 'verified', is not proof that an artifact exists.
"""
import argparse
import datetime as dt
import json
from pathlib import Path
import sys

if not __package__:
    sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from worker import queue_ops, provenance  # noqa: E402


def index(queue):
    if not isinstance(queue, dict) or not isinstance(queue.get("items"), list):
        raise ValueError("queue must contain an items array")
    by = {}
    for i in queue["items"]:
        if not isinstance(i, dict) or not isinstance(i.get("id"), str) or not i["id"] or i["id"] in by:
            raise ValueError("missing or duplicate item ID")
        blockers = i.get("blocked_by", [])
        if not isinstance(blockers, list) or any(not isinstance(b, str) or not b for b in blockers):
            raise ValueError("blockers must be an array of nonempty item IDs")
        by[i["id"]] = i
    return by


def observe(queue, item, as_of):
    """Ready is ordinary worker admission only, not a verified success or allocation decision."""
    by = index(queue)
    ready = [row["id"] for row in queue_ops.ready(queue, as_of)]
    target = by.get(item)
    blockers = []
    if target is not None:
        for bid in target.get("blocked_by", []):
            row = by.get(bid)
            blockers.append({"id": bid, "present": row is not None,
                             "status": row.get("status") if row is not None else None,
                             "closure_class": provenance.classify_closure(row) if row is not None else None})
    return {"ready": ready, "item": {"id": item, "present": target is not None,
                                     "ready": item in ready, "blockers": blockers}}


def compare(before, after, item, as_of):
    """Compare complete hypothetical snapshots without editing either one."""
    if not isinstance(item, str) or not item:
        raise ValueError("item must be a nonempty ID")
    if not isinstance(as_of, dt.datetime) or as_of.utcoffset() is None:
        raise ValueError("as-of time must be timezone-aware")
    left, right = observe(before, item, as_of), observe(after, item, as_of)
    a, b = set(left["ready"]), set(right["ready"])
    return {"as_of": as_of.isoformat(), "scope": "hypothetical worker admission; not an execution or authorization",
            "before": left, "after": right,
            "newly_ready": sorted(b - a), "no_longer_ready": sorted(a - b)}


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("before", type=Path)
    p.add_argument("after", type=Path)
    p.add_argument("item")
    p.add_argument("--as-of", required=True)
    a = p.parse_args()
    print(json.dumps(compare(json.loads(a.before.read_text()), json.loads(a.after.read_text()),
                             a.item, dt.datetime.fromisoformat(a.as_of.replace("Z", "+00:00"))),
                     indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
