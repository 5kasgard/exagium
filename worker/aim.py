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


def decide_grow_prune(scores, plans_by_kind, prune_after):
    """P42 step 3: fixed grow/prune decision over the scored kinds. Pure.

    scores: {kind: input} where input is either a dict score() accepts or a number. Values that are None
    (or whose dict scores None) are skipped.
    plans_by_kind: {kind: [plan, ...]} — attempts tried per kind; each plan's 'beating' is the count of
    measured results beating the best-known bar.
    prune_after: number of plans after which a kind with zero beating results becomes WATCH.

    Returns {kind: 'GROW' | 'WATCH'}: the top-ranked scoreable kind (by expected measured results per
    free-compute hour) is GROW; any kind with at least prune_after plans and no beating results is WATCH.
    """
    ranked = []
    for k, s in scores.items():
        v = score(s) if isinstance(s, dict) else s
        if v is not None:
            ranked.append((v, k))
    ranked.sort(key=lambda x: (-x[0], x[1]))
    out = {}
    for v, k in ranked:
        plans = plans_by_kind.get(k) or []
        beating = sum(int(p.get('beating') or 0) for p in plans)
        if len(plans) >= prune_after and beating == 0:
            out[k] = 'WATCH'
    for v, k in ranked:
        if k not in out:
            out[k] = 'GROW'
            break
    return out
