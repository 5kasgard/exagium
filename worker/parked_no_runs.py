"""K104 step 1: decide a parked item with no run from its own record, not a guess."""

# Evidence terms. A record only decides when one of these appears; otherwise it stays 'unknown'.
RESPLIT = ("resplit", "split again", "too big", "too large", "break up", "breakdown")
REJECT = ("reject", "duplicate", "invalid", "not a bug", "wontfix", "won't fix", "out of scope", "no longer")
PARK = ("park", "defer", "wait", "hold", "owner", "blocked", "dependency")


def _record_texts(item):
    for r in item.get("runs") or []:
        if isinstance(r, dict):
            for key in ("result", "outcome", "reason", "note", "notes"):
                if r.get(key):
                    yield str(r[key]).lower()
    for key in ("notes", "note", "reason"):
        if item.get(key):
            yield str(item[key]).lower()


def decide(item):
    """Return 'resplit', 'park', 'reject', or 'unknown' using only the item record.

    A no-run parked item has no history to read except split_tried and notes, so an
    item whose record matches no reason stays parked ('unknown') rather than guessed.
    """
    if item.get("split_tried"):
        return "resplit"
    for t in _record_texts(item):
        if any(w in t for w in REJECT):
            return "reject"
        if any(w in t for w in RESPLIT):
            return "resplit"
        if any(w in t for w in PARK):
            return "park"
    return "unknown"
