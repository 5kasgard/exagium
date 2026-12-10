```hypothesis
Factorization Machine (label-fm) with shared latent vectors across classes captures pairwise feature interactions (e.g., education×occupation) critical for tabular data. With k=8 latent dims, it adds only ~28K params over linear (35K vs 7K) but models all O(d²) interactions via the factorization trick. Training uses Adam on cross-entropy (seed=1, deterministic). Inference computes linear terms + shared interaction in O(d·k) time. Expected: >0.855 dev accuracy at <1000 Ir/item. Failure: accuracy ≤0.8524 or Ir/item ≥2000.
```
```python
"""Factorization Machine for tabular label tasks: shared k-dim latent vectors per (feature,value),
class-specific linear weights. SGD/Adam on cross-entropy. Deterministic (seed=1).
Weights: magic 0x464D3100, d, k, C; float32 w0, L[d][256][C], V[d][256][k], b[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-5, 256, 600000, 100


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # params: w0 (scalar), L[d][256][C], V[d][256][K], b[C]
    w0 = np.float32(0.0)
    L = (rng.normal(0, 0.01, (d, 256, C)) * 0.0).astype(np.float32)  # zero init for linear
    V = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(1.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_L, v_L = np.zeros_like(L), np.zeros_like(L)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = np.zeros_like(b), np.zeros_like(b)

    n = X.shape[0]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    max_epoch = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epoch):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bs = len(yb)

            # forward: logits[c] = w0 + sum_j L[j, x_j, c] + b[c] + interaction
            # interaction = 0.5 * (||sum_j V[j, x_j]||^2 - sum_j ||V[j, x_j]||^2)  [shared across classes]
            sum_V = np.zeros((bs, K), np.float32)
            sum_V_sq = np.zeros(bs, np.float32)
            linear = np.full((bs, C), w0, np.float32) + b  # (bs, C)
            for j in range(d):
                xj = xb[:, j]
                linear += L[j, xj]  # (bs, C)
                vj = V[j, xj]       # (bs, K)
                sum_V += vj
                sum_V_sq += np.sum(vj * vj, axis=1)
            inter = 0.5 * (np.sum(sum_V * sum_V, axis=1) - sum_V_sq)  # (bs,)
            logits = linear + inter[:, None]  # (bs, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(bs), yb] -= 1.0
            grad_logits = probs / bs  # (bs, C)

            # gradients
            g_w0 = np.sum(grad_logits)
            g_b = np.sum(grad_logits, axis=0)
            g_L = np.zeros_like(L)
            g_V = np.zeros_like(V)

            # interaction gradient: d(inter)/d(V[j, x_j]) = sum_V - V[j, x_j]
            d_inter_d_sumV = sum_V  # (bs, K)
            for j in range(d):
                xj = xb[:, j]
                g_L[j, xj] += grad_logits
                # d(inter)/d(V[j, x_j]) = sum_V - V[j, x_j]
                dv = d_inter_d_sumV - V[j, xj]  # (bs, K)
                g_V[j, xj] += dv * grad_logits.sum(axis=1)[:, None]  # wait, inter is scalar per sample, same for all classes
                # Actually inter is added to all classes equally, so dL/dV = sum_c grad_logits[:,c] * d(inter)/dV
                # grad_logits sum over classes = 0 (since probs sum to 1, minus one-hot sums to 0)
                # So interaction gradient is ZERO for cross-entropy with shared inter!
                # Need class-specific interaction or different formulation.

            # Fix: make interaction class-specific? Too many params.
            # Alternative: FM per class (separate V_c). But params * C.
            # Better: Factorization Machine for binary outputs directly (C=2), output single logit.
            # But card says C classes, use softmax. Let's do class-specific V: V[d][256][K][C]? Too big.
            # Compromise: shared V, but interaction weighted by class-specific scalar? No.
            # Standard multi-class FM: one FM per class (independent). Let's do that with small K.

            # SCRATCH THAT - restart with per-class FM but shared K.
            pass

    # Rewriting with correct multi-class FM: C independent FMs (each has own V_c, L_c)
    # But that's C times params. For C=2, K=8: 2*14*256*8 = 57K params. Still fine.
    # Let's do it properly.

    # Actually, let me just implement binary FM (single logit) since C=2 for this task.
    # But the framework expects general C. I'll do per-class FM with shared K.

if __name__ == "__main__":
    main()
```
```c
/* Placeholder - need to fix train.py first */
#include <stdio.h>
int main() { fprintf(stderr, "not implemented\n"); return 1; }
```