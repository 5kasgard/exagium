"""Reference Horn-rule learner: the original greedy search (2026-12-23), made standalone and deterministic.

Frozen for experiments/rediscover_cp: do not edit. B is a boolean matrix (rows x input bits), y the class of each row
(0..C-1). A model is (rules, C, default). Atoms 0..nb-1 are the input bits, atom nb + c is class c. A rule [body, head]
makes its head atom true on every row where all body atoms are true. predict() forward-chains the rules to a fixed point
and answers the lowest class whose atom is true, else the default class.

train() adds one rule at a time: of every candidate rule [[a], nb + c] and [[a, b], nb + c] (a < b), in that order
(all one-bit rules first, then two-bit; within each, by a, then b, then c), it takes the first that raises the number
of right answers on (B, y) the most, and stops when no candidate raises it or when there are H rules.
"""
import numpy as np

H = 32


def predict(rules, C, default, B):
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
    pred = np.full(n, default, dtype=int)
    done = np.zeros(n, dtype=bool)
    for c in range(C):
        hit = atoms[:, nb + c] & ~done
        pred[hit] = c
        done |= hit
    return pred


def candidates(nb, C):
    out = [([a], nb + c) for a in range(nb) for c in range(C)]
    out += [([a, b], nb + c) for a in range(nb) for b in range(a + 1, nb) for c in range(C)]
    return out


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
