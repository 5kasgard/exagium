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
    n, nb = B.shape
    default = int(np.bincount(y, minlength=C).argmax())
    cands = candidates(nb, C)
    Bf = B.astype(np.float64)
    iu = np.triu_indices(nb, 1)
    ar = np.arange(C)
    eq = (y[:, None] == ar[None, :]).astype(np.float64)
    A = np.zeros((n, C), dtype=bool)   # A[r, c]: class atom c is true on row r
    rules = []
    while len(rules) < h:
        # Current prediction: lowest true class, else default.
        L = np.full(n, C)
        for c in range(C - 1, -1, -1):
            L[A[:, c]] = c
        pred = np.where(L < C, L, default)
        good = pred == y
        # Adding [body] -> nb+c changes only rows where body holds, c is not yet true,
        # and no lower class is true; the change in right answers is W summed over those rows.
        W = ((~A) & (L[:, None] > ar[None, :])) * (eq - good[:, None])
        single = Bf.T @ W                                  # (nb, C) for [a] -> c
        Bw = Bf[:, :, None] * W[:, None, :]
        G = np.tensordot(Bf, Bw, axes=([0], [0]))          # (nb, nb, C) for [a, b] -> c
        deltas = np.concatenate([single.ravel(), G[iu].ravel()])   # same order as candidates()
        k = int(np.argmax(deltas))                         # first maximum: the reference tie-break
        if deltas[k] <= 0:
            break
        body, head = cands[k]
        rules.append([body, head])
        A[:, head - nb] |= B[:, body].all(axis=1)
    return rules
