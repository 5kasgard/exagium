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


def count_beating(kind, results):
    """P42 step 2b: number of measured results for `kind` that beat its best-known bar.

    A result counts only if its bar comparison passes both controls (P5d-style rule).
    Result records have fields: kind, value, bar, control_a, control_b (all optional).
    Returns 0 for a kind with no records or when the bar is missing.
    """
    n = 0
    for r in results:
        if r.get('kind') != kind:
            continue
        bar = r.get('bar')
        val = r.get('value')
        if bar is None or val is None:
            continue
        if not (r.get('control_a') and r.get('control_b')):
            continue
        if val > bar:
            n += 1
    return n
