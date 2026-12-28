```hypothesis
Family: multiclass order-2 factorization machine (explicit pairwise pixel interactions).
score_c = b_c + x̂·L_c + Σ_r U_rc · ½[(Σ_j V_jr x̂_j)² − Σ_j V_jr² x̂_j²], x̂ standardized per pixel.
Captures interactions like GBDT but inference is O(d·R), table-free; rank R chosen on the tuning split (last 20% of train.in order), then retrained on all train.
Expect dev accuracy ≥ label-gbdt (0.9791) at far lower instructions/item; fails if accuracy < 0.976 or cost > ~20k Ir/item.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 7
LR = 1e-3
L2 = 1e-4
BATCH = 64
TUNE_EPOCHS = 120
FINAL_EPOCHS = 400
R_CANDIDATES = [8, 16, 32]
MAGIC = 0x464D5421


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def probs(scores):
    scores = scores - scores.max(axis=1, keepdims=True)
    p = np.exp(scores)
    p /= p.sum(axis=1, keepdims=True)
    return p


def train_fm(Z, y, R, C, rng, epochs):
    n, d = Z.shape
    scale = 1.0 / math.sqrt(d)
    L = rng.uniform(-scale, scale, (d, C)).astype(np.float64)
    b = np.zeros(C, np.float64)
    V = rng.normal(0.0, scale, (d, R)).astype(np.float64)
    U = rng.normal(0.0, 1.0 / math.sqrt(R), (R, C)).astype(np.float64)
    params = [L, b, V, U]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Z[idx]
            yy = y[idx]
            m = x.shape[0]
            S = x @ V
            Q = (x * x) @ (V * V)
            inter = 0.5 * (S * S - Q)
            scores = x @ L + inter @ U + b
            p = probs(scores)
            p[np.arange(m), yy] -= 1.0
            p /= m
            dinter = p @ U.T
            dS = dinter * S
            dQ = dinter * (-0.5)
            dV = x.T @ dS + 2.0 * V * ((x * x).T @ dQ)
            grads = [x.T @ p + L2 * L, p.sum(axis=0), dV + L2 * V, inter.T @ p + L2 * U]
            t += 1
            for i, (param, gr) in enumerate(zip(params, grads)):
                mt, vt = state[i]
                mt = 0.9 * mt + 0.1 * gr
                vt = 0.999 * vt + 0.001 * gr * gr
                bc1 = 1.0 - 0.9 ** t
                bc2 = 1.0 - 0.999 ** t
                param -= LR * (mt / bc1) / (np.sqrt(vt / bc2) + 1e-8)
                state[i] = (mt, vt)
    return L, b, V, U


