```hypothesis
Family: label-fm (Factorization Machine). Captures pairwise feature interactions via low-rank factorization (rank=4) on standardized pixels, generalizing the linear model. Optdigits pixels have strong local correlations; FM models these with O(d*r) parameters per class. Expected to beat label-linear (96.13%) near label-mlp16 (97.7%) at lower cost (no hidden layer activations). If dev accuracy ≤ 96.13%, the rank-4 FM fails to capture useful interactions for this task.
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy.
Encodes ordinal as z-scored, categorical as one-hot. FM with rank r=4.
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exports per-byte lookup tables for linear and factor parts.
Format: int32 magic 0x464D4C31, d, k, r, C; float32 T_lin[d][256][C], T_fac[d][256][C][r], bias[C]."""
import json, math, struct, sys

import numpy as np

R = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def softmax_cross_entropy_grad(scores, y):
    n = scores.shape[0]
    scores = scores - scores.max(axis=1, keepdims=True)
    exp = np.exp(scores)
    probs = exp / exp.sum(axis=1, keepdims=True)
    probs[np.arange(n), y] -= 1.0
    return probs / n


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    rng = np.random.default_rng(SEED)

    enc = []
    off = []
    k = 0
    for j, t in enumerate(types):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E = ((np.arange(256) - mu) / sd)[:, None]
            enc.append(E)
            off.append((k, 1))
            k += 1
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float64)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            off.append((k, len(vals)))
            k += len(vals)

    Z_list = [E[X[:, j]] for j, E in enumerate(enc)]
    Z = np.concatenate(Z_list, axis=1).astype(np.float32)
    n = Z.shape[0]

    bias = np.zeros(C, dtype=np.float32)
    w = np.zeros((C, k), dtype=np.float32)
    V = (rng.normal(0, 0.01, (C, k, R))).astype(np.float32)

    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            b = z.shape[0]

            scores = np.zeros((b, C), dtype=np.float32)
            for c in range(C):
                linear = z @ w[c] + bias[c]
                A = z @ V[c]
                B = (z**2) @ (V[c]**2)
                inter = 0.5 * (np.sum(A**2, axis=1) - np.sum(B, axis=1))
                scores[:, c] = linear + inter

            g = softmax_cross_entropy_grad(scores, yy)

            t += 1
            for c in range(C):
                gc = g[:, c]
                db = gc.sum()
                m_bias[c] = 0.9 * m_bias[c] + 0.1 * db
                v_bias[c] = 0.999 * v_bias[c] + 0.001 * db * db
                bias[c] -= LR * (m_bias[c] / (1 - 0.9**t)) / (np.sqrt(v_bias[c] / (1 - 0.999**t)) + 1e-8)

                dw = z.T @ gc + L2 * w[c]
                m_w[c] = 0.9 * m_w[c] + 0.1 * dw
                v_w[c] = 0.999 * v_w[c] + 0.001 * dw * dw
                w[c] -= LR * (m_w[c] / (1 - 0.9**t)) / (np.sqrt(v_w[c] / (1 - 0.999**t)) + 1e-8)

                A = z @ V[c]
                term1 = z.T @ (gc[:, None] * A)
                term2 = V[c] * ((z**2).T @ gc)[:, None]
                dV = term1 - term2 + L2 * V[c]
                m_V[c] = 0.9 * m_V[c] + 0.1 * dV
                v_V[c] = 0.999 * v_V[c] + 0.001 * dV * dV
                V[c] -= LR * (m_V[c] / (1 - 0.9**t)) / (np.sqrt(v_V[c] / (1 - 0.999**t)) + 1e-8)

    T_lin = np.zeros((d, 256, C), dtype=np.float32)
    T_fac = np.zeros((d, 256, C, R), dtype=np.float32)

    for j in range(d):
        E = enc[j]
        start, dim = off[j]
        for c in range(C):
            w_c_j = w[c, start:start+dim]
            V_c_j = V[c, start:start+dim]
            T_lin[j, :, c] = E @ w_c_j
            T_fac[j, :, c, :] = E @ V_c_j

    T_lin_flat = T_lin.reshape(-1)
    T_fac_flat = T_fac.reshape(-1)
    bias_flat = bias.astype(np.float32)

    magic = 0x464D4C31
    header = struct.pack("<5i", magic, d, k, R, C)
    out = header + T_lin_flat.tobytes() + T_fac_flat.tobytes() + bias_flat.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine (rank R) for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index.
 * Weights format: int32 magic(0x464D4C31), d, k, R, C; float32 T_lin[d][256][C], T_fac[d][256][C][R], bias[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include