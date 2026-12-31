"""Horn-rule learner for experiments/rediscover_cp (the file a worker may change).

train() must return exactly the rules that rcp_reference.train() returns for the same (B, y, C, h): same rules, same order.
rcp_reference.py says what the rules mean and how ties are broken. As it stands, train() is the reference search itself,
which is correct but slow: at 3,800 rows, 256 input bits, 10 classes and 32 rules it runs for many hours.
"""
import numpy as np

from rcp_reference import H, candidates, predict  # noqa: F401  shared meaning of rules and predictions


def train(B, y, C, h=None):
    """Return the rules, in the order they were added.

    Bodies are input bits only, so a rule fires on a row exactly when its body is true there, and the answer on a row is
    the lowest class whose rule fires (else the default). Adding [body, nb + c] changes the answer only on rows where the
    body is true and no class below c already fires, so its gain is computed for every candidate at once. Candidates are
    laid out as in rcp_reference.candidates(): one-bit bodies, then pairs in order, each with classes c in order, and the
    first maximum wins. A body true on no row has gain 0 and is never picked, which is the same as skipping it.
    """
    h = H if h is None else h
    B = np.asarray(B, dtype=bool)
    y = np.asarray(y)
    n, nb = B.shape
    default = int(np.bincount(y, minlength=C).argmax())
    pa, pb = np.triu_indices(nb, k=1)
    cls = np.arange(C)
    rules = []
    L = np.full(n, C)  # lowest class whose atom is true on each row (C: none)
    while len(rules) < h:
        ok = np.where(L < C, L, default) == y
        lt = L[:, None] > cls[None, :]
        W = (lt & (y[:, None] == cls[None, :])).astype(np.float32) - (lt & ok[:, None]).astype(np.float32)
        D = [B.T.astype(np.float32) @ W]
        for s in range(0, len(pa), 4096):
            F = (B[:, pa[s:s + 4096]] & B[:, pb[s:s + 4096]]).astype(np.float32)
            D.append(F.T @ W)
        D = np.vstack(D)
        if D.size == 0 or D.max() <= 0:
            break
        k = int(D.argmax())
        i, c = k // C, k % C
        if i < nb:
            body, f = [i], B[:, i]
        else:
            a, b = int(pa[i - nb]), int(pb[i - nb])
            body, f = [a, b], B[:, a] & B[:, b]
        rules.append([body, nb + c])
        L = np.where(f & (c < L), c, L)
    return rules
