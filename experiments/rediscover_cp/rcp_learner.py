"""Horn-rule learner for experiments/rediscover_cp (the file a worker may change).

train() must return exactly the rules that rcp_reference.train() returns for the same (B, y, C, h): same rules, same order.
rcp_reference.py says what the rules mean and how ties are broken. As it stands, train() is the reference search itself,
which is correct but slow: at 3,800 rows, 256 input bits, 10 classes and 32 rules it runs for many hours.
"""
import numpy as np

from rcp_reference import H, candidates, predict  # noqa: F401  shared meaning of rules and predictions


def train(B, y, C, h=None):
    """Return the rules, in the order they were added."""
    h = H if h is None else h
    B = np.asarray(B, dtype=bool)
    y = np.asarray(y)
    nb = B.shape[1]
    default = int(np.bincount(y, minlength=C).argmax())
    rules = []
    # low[r]: the lowest class true on row r under the rules so far, C if none is (then the default answers).
    # cur[r]: the current prediction, which is what predict(rules, C, default, B) gives on row r.
    low = np.full(len(y), C, dtype=int)
    cur = np.full(len(y), default, dtype=int)
    best = int((cur == y).sum())
    cands = candidates(nb, C)
    while len(rules) < h:
        top, pick = best, None
        last = None
        for body, head in cands:
            key = tuple(body)
            if key != last:
                # only rows the body covers can change, so only those are scored
                last = key
                idx = np.flatnonzero(B[:, body].all(axis=1))
                yi = y[idx]
                lo = low[idx]
                old = int((cur[idx] == yi).sum())
            # a covered row answers the lowest true class, so adding class c gives min(lo, c)
            new = int((np.minimum(lo, head - nb) == yi).sum())
            right = best + new - old
            if right > top:
                top, pick = right, [body, head]
        if pick is None:
            break
        rules.append(pick)
        best = top
        body, head = pick
        idx = np.flatnonzero(B[:, body].all(axis=1))
        low[idx] = np.minimum(low[idx], head - nb)
        cur = np.where(low < C, low, default)
    return rules
