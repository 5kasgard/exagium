"""Horn-rule learner for experiments/rediscover_cp (the file a worker may change).

train() must return exactly the rules that rcp_reference.train() returns for the same (B, y, C, h): same rules, same order.
rcp_reference.py says what the rules mean and how ties are broken. As it stands, train() is the reference search itself,
which is correct but slow: at 3,800 rows, 256 input bits, 10 classes and 32 rules it runs for many hours.
"""
import numpy as np

from rcp_reference import H, candidates, predict  # noqa: F401  shared meaning of rules and predictions


def _score_all(B, y, C, rules, cands):
    """Index of the candidate rule whose one-step accuracy gain is largest (first wins ties), else None.

    Same prediction semantics as rcp_reference.predict: forward-chain `rules` to a fixed point once,
    then for each candidate ([a] or [a, b] -> class c) the rows where the body is true take class c
    when they have no class yet or c is lower than their current one; every other row is unchanged.
    Never writes into B or y.
    """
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
    default = int(np.bincount(y, minlength=C).argmax())
    p0 = np.full(n, default, dtype=int)
    done = np.zeros(n, dtype=bool)
    for c in range(C):
        hit = atoms[:, nb + c] & ~done
        p0[hit] = c
        done |= hit
    right0 = p0 == y
    Bf = B.astype(np.float64)
    gains = np.zeros(len(cands))
    for c in range(C):
        take = (~done) | (c < p0)
        d = (take & (y == c) & ~right0).astype(np.float64) - (take & right0 & (y != c)).astype(np.float64)
        gains[np.arange(nb) * C + c] = Bf.T @ d
        G = Bf.T @ (Bf * d[:, None])
        iu, ju = np.triu_indices(nb, 1)
        gains[nb * C + (iu * nb - iu * (iu + 1) // 2 + (ju - iu - 1)) * C + c] = G[iu, ju]
    k = int(gains.argmax())
    return k if gains[k] > 0 else None


def train(B, y, C, h=None):
    """Return the rules, in the order they were added."""
    h = H if h is None else h
    B = np.asarray(B, dtype=bool)
    y = np.asarray(y)
    nb = B.shape[1]
    default = int(np.bincount(y, minlength=C).argmax())
    rules = []
    cands = candidates(nb, C)
    while len(rules) < h:
        k = _score_all(B, y, C, rules, cands)
        if k is None:
            break
        body, head = cands[k]
        rules.append([body, head])
    return rules
