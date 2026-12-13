```hypothesis
Family: label-fm (Factorization Machine, binary). 
Why: Adult has strong pairwise interactions (education×occupation, marital-status×sex, capital-gain×hours) that linear models miss. FM captures all pairwise interactions via low-rank latent vectors (dim k=8) with O(d*k) inference cost, adding ~3x overhead vs linear. 
Failure signal: If dev accuracy ≤ label-linear (0.8524) or Ir/item > 5000, interactions don't justify cost.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: each of d features has 256 possible values; learn per-value bias and k-dim latent vector.
Binary logistic loss, Adam, L2 reg. Exports: magic 0x464D3130, d, k; float32 bias, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-3, 256, 300000, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    bias = np.zeros(1, np.float32)
    W = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    params = [bias, W, V]
    state = [
        (np.zeros_like(bias), np.zeros_like(bias)),
        (np.zeros_like(W), np.zeros_like(W)),
        (np.zeros_like(V), np.zeros_like(V)),
    ]
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            linear = bias[0] + np.sum(W[np.arange(d), xb.T], axis=0)
            V_sel = V[np.arange(d)[:, None], xb.T].transpose(1, 0, 2)
            sum_v = V_sel.sum(axis=1)
            sum_sq = (V_sel ** 2).sum(axis=1)
            interaction = 0.5 * ((sum_v ** 2 - sum_sq).sum(axis=1))

            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            grad_score = (p - yb).astype(np.float32)

            g_bias = np.float32(grad_score.mean())
            g_W = np.zeros_like(W)
            for j in range(d):
                np.add.at(g_W[j], xb[:, j], grad_score)
            g_W /= bsz
            g_W += L2 * W

            g_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                for k in range(K):
                    g_vjk = (sum_v[:, k] - V[j, vals, k]) * grad_score
                    np.add.at(g_V[j, :, k], vals, g_vjk)
            g_V /= bsz
            g_V += L2 * V

            grads = [g_bias, g_W, g_V]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                if i == 0:
                    m = m * 0.9 + 0.1 * gr
                    v = v * 0.999 + 0.001 * gr * gr
                    m_hat = m / (1 - 0.9 ** t)
                    v_hat = v / (1 - 0.999 ** t)
                    p -= LR * m_hat / (np.sqrt(v_hat) + 1e-