"""Horn-rule learner for experiments/rediscover_cp (the file a worker may change).

train() must return exactly the rules that rcp_reference.train() returns for the same (B, y, C, h): same rules, same order.
rcp_reference.py says what the rules mean and how ties are broken. As it stands, train() is the reference search itself,
which is correct but slow: at 3,800 rows, 256 input bits, 10 classes and 32 rules it runs for many hours.
"""
import numpy as np

from rcp_reference import H, candidates, predict  # noqa: F401  shared meaning of rules and predictions


def train(B, y, C, h=None):
    """Return the rules, in the order they were added.

    Same rules as rcp_reference.train(), without scoring every candidate on every row. A rule's body reads input bits
    only, so the answer for a row is the lowest class any rule has fired for (else the default). Adding [body, c] on
    rows M changes those rows' answers to min(answer, c) and no others, so each candidate's gain is a sum over rows of
    a per-(row, class) change, computed for all candidates by matrix products. Ties go to the first candidate in the
    reference's order (np.argmax returns the first maximum).
    """
    h = H if h is None else h
    B = np.asarray(B, dtype=bool)
    y = np.asarray(y)
    n, nb = B.shape
    default = int(np.bincount(y, minlength=C).argmax())
    Bf = B.astype(np.float32)          # a copy; B and y are not written
    iu, ju = np.triu_indices(nb, 1)    # pairs a < b, in the reference's order
    cls = np.arange(C)
    low = np.full(n, C)                # lowest class fired for each row, C if none
    rules = []
    while len(rules) < h:
        ok = np.where(low < C, low, default) == y
        new = np.minimum(low[:, None], cls[None, :]) == y[:, None]
        d = new.astype(np.float32) - ok[:, None].astype(np.float32)
        single = Bf.T @ d                                  # [a, c]: gain of [[a], nb + c]
        pair = np.empty((nb, nb, C), dtype=np.float32)     # [a, b, c]: gain of [[a, b], nb + c]
        for c in range(C):
            pair[:, :, c] = Bf.T @ (Bf * d[:, c:c + 1])
        vals = np.concatenate([single.ravel(), pair[iu, ju].ravel()])
        if vals.size == 0:
            break
        k = int(vals.argmax())
        if vals[k] <= 0:
            break
        if k < nb * C:
            a, c = divmod(k, C)
            body, M = [int(a)], B[:, a]
        else:
            p, c = divmod(k - nb * C, C)
            a, b = int(iu[p]), int(ju[p])
            body, M = [a, b], B[:, a] & B[:, b]
        rules.append([body, nb + int(c)])
        low = np.where(M, np.minimum(low, c), low)
    return rules
