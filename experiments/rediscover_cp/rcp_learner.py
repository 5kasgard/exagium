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
    Bf = B.astype(np.float32)
    # Bodies are input bits only, so a rule's effect is one step: class c is true on the rows where its body holds.
    # m[r] is the lowest class true on row r (C if none), so the answer is m[r] if m[r] < C else default.
    m = np.full(n, C, dtype=np.int64)
    upper = np.triu(np.ones((nb, nb), dtype=bool), k=1)
    rules = []
    while len(rules) < h:
        cur = np.where(m < C, m, default)
        cur_eq = (cur == y).astype(np.float32)
        # D[r, c]: change in right answers on row r if class c became true there.
        D = np.stack([(np.minimum(m, c) == y).astype(np.float32) - cur_eq for c in range(C)], axis=1)
        S = np.rint(Bf.T @ D).astype(np.int64)                                   # singles: (a, c)
        G = np.stack([(Bf * D[:, c:c + 1]).T @ Bf for c in range(C)], axis=2)    # pairs: (a, b, c)
        G = np.rint(G).astype(np.int64)
        G[~upper] = -10 ** 9                                                     # only a < b
        si = int(S.argmax())
        pi = int(G.argmax())
        sv, pv = int(S.flat[si]), int(G.flat[pi])
        if max(sv, pv) <= 0:   # no candidate raises the right count
            break
        if sv >= pv:           # singles come first in the reference's order, so they win ties
            a, c = divmod(si, C)
            body = [int(a)]
        else:
            a, rem = divmod(pi, nb * C)
            b, c = divmod(rem, C)
            body = [int(a), int(b)]
        c = int(c)
        rules.append([body, nb + c])
        M = B[:, body].all(axis=1)
        m = np.where(M, np.minimum(m, c), m)
    return rules
