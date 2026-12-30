"""Test tables for experiments/rediscover_cp: a boolean matrix B and classes y with some planted two-bit rules and noise."""
import numpy as np


def table(seed, n, nb, C, planted=3, p=0.3, noise=0.05):
    rng = np.random.default_rng(seed)
    B = rng.random((n, nb)) < p
    y = np.zeros(n, dtype=int)
    for _ in range(planted):
        a, b = rng.choice(nb, size=2, replace=nb < 2)
        c = int(rng.integers(1, C)) if C > 1 else 0
        y[B[:, a] & B[:, b] & (y == 0)] = c
    flip = rng.random(n) < noise
    y[flip] = rng.integers(0, C, int(flip.sum()))
    return B, y
