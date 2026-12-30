"""Horn-rule learner for experiments/rediscover_cp (the file a worker may change).

train() must return exactly the rules that rcp_reference.train() returns for the same (B, y, C, h): same rules, same order.
rcp_reference.py says what the rules mean and how ties are broken. train() scores every candidate rule in one pass per
rule via _score_all, which keeps the reference's search order and tie choice but runs in seconds at full size.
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
    while len(rules) < h:
        S = _score_all(rules, B, y, C, default)
        m = float(S.max())
        if m <= 0:
            break
        hit = S[np.arange(nb), np.arange(nb), :] == m
        if hit.any():
            a, c = np.unravel_index(hit.argmax(), hit.shape)
            pick = [[a], nb + c]
        else:
            P = S.copy()
            P[np.tril_indices(nb)] = -1.0
            a, b, c = np.unravel_index((P == m).argmax(), P.shape)
            pick = [[a, b], nb + c]
        rules.append(pick)
        best += int(m)
    return rules


def _score_all(rules, B, y, C, default):
    n, nb = B.shape
    atoms = np.zeros((n, nb + C), dtype=bool)
    atoms[:, :nb] = B
    for _ in range(len(rules) + 1):
        new = atoms.copy()
        for body, head in rules:
            new[:, head] |= atoms[:, body].all(axis=1)
        if np.array_equal(new, atoms):
            break
        atoms = new
    lo = np.full(n, -1, dtype=np.int64)
    for c in range(C):
        lo[(lo < 0) & atoms[:, nb + c]] = c
    y = np.asarray(y, dtype=np.int64)
    M = np.zeros((n, C), dtype=np.float32)
    no = np.nonzero(lo < 0)[0]
    M[no, y[no]] += 1.0
    M[no[y[no] == default], :] -= 1.0
    r = np.nonzero(y < lo)[0]
    M[r, y[r]] += 1.0
    r = np.nonzero(y == lo)[0]
    for c in range(C - 1):
        M[r[y[r] > c], c] -= 1.0
    Bf = B.astype(np.float32)
    S = np.empty((nb, nb, C), dtype=np.float32)
    for c in range(C):
        S[:, :, c] = Bf.T @ (Bf * M[:, c:c + 1])
    return S
