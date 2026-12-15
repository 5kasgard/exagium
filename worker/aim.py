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


def beat_count(results, bar):
    """Count measured results that beat the best-known bar per kind.

    results: list of dicts with 'kind' (str) and 'score' (numeric).
    bar: dict mapping kind -> best_known_score (numeric).
    Returns: dict mapping each kind in bar to the number of results with that kind
    whose score > bar[kind]. Kinds with no results get 0.
    """
    out = {k: 0 for k in bar}
    for r in results:
        k = r.get('kind')
        s = r.get('score')
        if k in bar and s is not None and s > bar[k]:
            out[k] += 1
    return out
