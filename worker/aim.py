"""P42 step 1a: per-kind score for aim selection.

Pure score(kind) that returns None when the kind cannot be scored (no published headroom bar, or no
evaluable metric), so a kind is left for later rather than guessed. Otherwise it weighs headroom,
evaluability, cleanliness and our record (capped at 3), and divides by card cost so cheaper cards rank higher.
"""

# Hypothesis, not measured: starting weights to be fitted against P42's results; do not treat as calibrated.
WEIGHTS = {'headroom': 0.35, 'evaluable': 0.25, 'clean': 0.2, 'record': 0.1, 'card_cost': 0.1}


def score(k):
    """Weighted score for one kind, or None when it cannot be scored.

    k: {headroom: 0-1 or None, evaluable: 0-1 or None, clean: 0-1, record: int count of measured
    results beating the best-known bar, card_cost: hours}. Returns None if headroom or evaluable
    is None: never guess. Otherwise: (headroom*w + evaluable*w + clean*w + min(record,3)/3*w) / (1 + card_cost).
    """
    h, e = k.get('headroom'), k.get('evaluable')
    if h is None or e is None:
        return None
    c = k.get('clean') or 0
    r = min(k.get('record') or 0, 3) / 3
    weighted = h * WEIGHTS['headroom'] + e * WEIGHTS['evaluable'] + c * WEIGHTS['clean'] + r * WEIGHTS['record']
    return weighted / (1 + (k.get('card_cost') or 0))


GROW, WATCH, HOLD = "GROW", "WATCH", "HOLD"


def _beating(plan):
    """Beating-result count in one plan record, accepting the small shapes plans use."""
    if not isinstance(plan, dict):
        return int(bool(plan))
    for key in ("beating_results", "beating", "record"):
        if key in plan:
            v = plan[key]
            return sum(1 for x in v if x) if isinstance(v, (list, tuple)) else int(v)
    if "beats" in plan:
        return int(bool(plan["beats"]))
    rs = plan.get("results") or []
    if not isinstance(rs, (list, tuple)):
        return int(bool(rs))
    return sum(1 for r in rs if ((r.get("beating") or r.get("beats")) if isinstance(r, dict) else bool(r)))


def _rate(v):
    """Expected measured results per free-compute hour from a score entry (a plain number is used as-is)."""
    if not isinstance(v, dict):
        return v
    if v.get("expected") is not None and v.get("free_hours"):
        return v["expected"] / v["free_hours"]
    return next((v[k] for k in ("results_per_hour", "expected_per_hour", "score", "value")
                 if v.get(k) is not None), None)


def decide_grow_prune(scores, plans_by_kind, prune_after):
    """Return kind -> GROW/WATCH/HOLD. Pure: only a decision, no queue item changes.

    Kinds are ranked by expected measured results per free-compute hour. A kind that has produced zero beating
    results after `prune_after` plans is WATCH (the status backlog.py wake uses). The best remaining kind(s) by
    that rate are GROW; all others HOLD.
    """
    ranked = sorted(((_rate(v), k) for k, v in scores.items() if _rate(v) is not None),
                    key=lambda p: (-p[0], str(p[1])))
    watch = {k for k, plans in plans_by_kind.items()
             if prune_after is not None and len(plans or []) >= prune_after
             and sum(_beating(x) for x in (plans or [])) == 0}
    out = {k: (WATCH if k in watch else HOLD) for k in scores}
    best = max((r for r, k in ranked if k not in watch), default=None)
    for r, k in ranked:
        if best is not None and r == best and k not in watch:
            out[k] = GROW
    return out
