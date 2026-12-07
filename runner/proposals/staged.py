"""Successive-halving core with e-value elimination (queue K72, updated P5e v2)."""
import math

# Ville's inequality + quadratic-variation drift bound (Waudby-Smith & Ramdas 2024, JRSS-B; P5e run 47704846855 showed
# fixed lam=0.5 Kelly-overbet on adult, recalling 0/43 winners): (c^2 / 2) * ln(1000) = ln(1 / 0.1) / 2 gives
# c = sqrt(1 / 3) ~= 0.5774, bounding zero-margin ties above cut=0.1 across up to 1,000 disagreements while remaining
# F_{t-1}-measurable (v accumulates d^2 strictly after step t's bet).
DEFAULT_C = math.sqrt(1.0 / 3.0)


def staged_select(scores, folds, lam=0.5, cut=0.1, keep=0.5, adaptive=False, c_scale=DEFAULT_C):
    names = list(scores)
    st = {n: {'e': 1.0, 'v': 0.0, 'alive': True, 'elim': None} for n in names}
    scored = 0
    prev = 0
    for f, end in enumerate(folds):
        for i in range(prev, end):
            for n in names:
                s = st[n]
                if not s['alive']:
                    continue
                d = scores[n][i] if i < len(scores[n]) else 0.0
                lam_t = min(lam, c_scale / math.sqrt(1.0 + s['v'])) if adaptive else lam
                s['e'] *= 1.0 + lam_t * d
                s['v'] += d * d
                scored += 1
                if s['e'] < cut:
                    s['alive'] = False
                    s['elim'] = f
        alive = [n for n in names if st[n]['alive']]
        if alive:
            k = max(1, int(len(alive) * keep + 0.5))
            ranked = sorted(alive, key=lambda n: st[n]['e'], reverse=True)
            keep_set = set(ranked[:k])
            for n in alive:
                if n not in keep_set:
                    st[n]['alive'] = False
                    st[n]['elim'] = f
        prev = end
        if not any(st[n]['alive'] for n in names):
            break
    survivors = [n for n in names if st[n]['alive']]
    elim = {n: st[n]['elim'] for n in names if st[n]['elim'] is not None}
    return {'survivors': survivors, 'scored_items': scored, 'eliminated_at': elim}


def scored_items(scores, folds, lam=0.5, cut=0.1, keep=0.5, adaptive=False, c_scale=DEFAULT_C):
    """Number of (candidate, item) pairs staged_select reads before elimination and keep."""
    return staged_select(scores, folds, lam, cut, keep, adaptive=adaptive, c_scale=c_scale)['scored_items']
