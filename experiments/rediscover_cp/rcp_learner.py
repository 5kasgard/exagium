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
    best = int((predict(rules, C, default, B) == y).sum())
    cands = candidates(nb, C)
    while len(rules) < h:
        top, pick = best, None
        for body, head in cands:
            right = int((predict(rules + [[body, head]], C, default, B) == y).sum())
            if right > top:
                top, pick = right, [body, head]
        if pick is None:
            break
        rules.append(pick)
        best = top
    return rules
