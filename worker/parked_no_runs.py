"""K104: decide a parked item with no parking run from its own record only.

If no field on the item gives evidence for a reason, it stays unknown (and parked).
"""


def decide(item):
    """Return 'resplit', 'park', 'reject', or 'unknown' for a parked item with no parking run."""
    if item.get("split_tried"):
        return "resplit"
    parts = [str(item.get("notes") or "")]
    for r in item.get("runs") or []:
        parts.append(str(r.get("result") or ""))
        parts.append(str(r.get("note") or ""))
    text = " ".join(parts).lower()
    if "reject" in text:
        return "reject"
    if "park" in text:
        return "park"
    return "unknown"
