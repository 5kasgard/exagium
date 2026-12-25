"""Greedy rules with every row in one matrix product per step, and an exact search over three-bit bodies. For the test in RULE.md."""
import sys, time
import numpy as np
sys.dont_write_bytecode = True
sys.path.insert(0, "/home/claude/forge/rev/look760/transfer")
import families as F


def gains(B, y, low, now, C, default):
    """G[c, a, b] = exact change in right answers when the rule [a, b] -> class c is added. Each row is in one product only."""
    nb = B.shape[1]; right = now == y
    G = np.empty((C, nb, nb), np.float32)
    free = B[right & (low == C)]; D = free.T @ free            # the default is right and no rule fires: every other class would spoil it
    lost = np.zeros((nb, nb), np.float32)                      # right by a rule of a higher class: a rule for c would spoil it
    for c in range(C - 1, -1, -1):
        g = B[~right & (y == c) & (low > c)]
        G[c] = g.T @ g - lost - (D if c != default else 0)
        r = B[right & (low == c)]
        if len(r): lost += r.T @ r
    return G


def third(B, y, low, now, C, default, floor):
    """best rule with exactly three bits and a gain above floor, or None; exact, with a bound on what a bit can still win"""
    right = now == y; best = (floor, None)
    can = ~right & (low > y)
    for d in range(B.shape[1] - 2):
        on = B[:, d] > 0
        if np.bincount(y[on & can], minlength=C).max() <= best[0]: continue
        S = B[on][:, d + 1:]
        G = gains(S, y[on], low[on], now[on], C, default)
        G[:, np.tril_indices(S.shape[1])[0], np.tril_indices(S.shape[1])[1]] = -np.inf
        m = G.max()
        if m > best[0]:
            c, a, b = (int(v) for v in np.unravel_index(int(G.argmax()), G.shape)); best = (float(m), ([d, d + 1 + a, d + 1 + b], c))
    return best


def train(card, X, y, seed, H, K, marks=()):
    """K = most bits in a body. Yields (rules so far, model) at each count in marks and at the end."""
    rng = np.random.default_rng(seed); bits = F.lgn_bits(card, X); C = card["n_classes"]
    B = F.apply_bits(bits, X).astype(np.float32); nb = B.shape[1]
    default = int(np.bincount(y).argmax()); rules = []; low = np.full(len(y), C); lower = np.tri(nb, nb, -1, dtype=bool)
    while len(rules) < H:
        now = np.where(low == C, default, low)
        G = gains(B, y, low, now, C, default)
        if K == 1: G[:, ~np.eye(nb, dtype=bool)] = -np.inf
        else: G[:, lower] = -np.inf
        best = float(G.max()); pick = None
        if best > 0:
            cands = np.argwhere(G == best); c, a, b = (int(v) for v in cands[rng.integers(len(cands))]); pick = ([a] if a == b else [a, b], c)
        if K == 3:
            g3, p3 = third(B, y, low, now, C, default, max(best, 0.0))
            if p3 is not None: best, pick = g3, p3
        if pick is None: break
        body, c = pick; rules.append([body, nb + c])
        low = np.where(B[:, body].all(axis=1), np.minimum(low, c), low)
        if len(rules) in marks: yield len(rules), dict(bits=bits, rules=list(rules), C=C, default=default)
    yield len(rules), dict(bits=bits, rules=rules, C=C, default=default)
