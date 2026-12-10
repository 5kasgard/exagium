"""Score a backlog kind for aiming work: one fixed formula over the kind's measured fields."""
WEIGHTS = {"headroom": 0.35, "evaluable": 0.25, "clean": 0.2, "record": 0.1, "card_cost": 0.1}


def score(k):
    """Return a 0..1-ish priority score for one kind, or None when headroom/evaluability is unknown."""
    headroom = k.get("headroom")
    evaluable = k.get("evaluable")
    if headroom is None or evaluable is None:
        return None
    record = min(k.get("record") or 0, 3) / 3
    weighted = (WEIGHTS["headroom"] * headroom
                + WEIGHTS["evaluable"] * evaluable
                + WEIGHTS["clean"] * (k.get("clean") or 0)
                + WEIGHTS["record"] * record)
    return weighted / (1 + (k.get("card_cost") or 0))
