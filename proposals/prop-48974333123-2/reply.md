```hypothesis
Family: label-fm (Factorization Machine). The Adult task has 14 mixed ordinal/categorical features where pairwise interactions (education×occupation, marital-status×relationship, capital-gain×hours-per-week) are known to be predictive. A rank-4 FM adds only ~18K parameters (vs linear's ~3.6K) and computes interactions in O(d·k) time via the (∑v)²−∑v² trick, so inference stays near linear speed. If dev accuracy ≤ 0.855 or Ir/item > 1200, the model does not justify its complexity.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: magic 0x464D3100, d, k, C; float32 W_lin[d][256][C], W_fm[d][256][k], b[C]."""
import json, math, struct, sys

import numpy as np

K = 4                 # FM rank
SEED, LR, L2, L2_FM, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 1e-4, 64, 600000, 100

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
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)
    # Linear weights: (d, 256, C)
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    # FM embeddings: (d, 256, K)
    W_fm = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [W_lin, W_fm, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]          # (B, d)
            yy = y[idx]          # (B,)

            # ---- forward ----
            # Linear part: sum_j W_lin[j, xi_j, :]  -> (B, C)
            lin = np.zeros((len(idx), C), np.float32)
            for j in range(d):
                lin += W_lin[j, xi[:, j], :]

            # FM part: 0.5 * ( (sum_j v_j)^2 - sum_j v_j^2 )  -> (B, C)
            # v_j = W_fm[j, xi_j, :]  (B, K)
            sum_v = np.zeros((len(idx), K), np.float32)
            sum_v2 = np.zeros((len(idx), K), np.float32)
            for j in range(d):
                v = W_fm[j, xi[:, j], :]
                sum_v += v
                sum_v2 += v * v
            fm = 0.5 * (sum_v * sum_v - sum_v2)  # (B, K)
            # Project FM vector to C classes via a small dense layer? 
            # Simpler: treat FM as K extra features with their own linear weights to C.
            # But to keep param count low and match "factorization machine" semantics,
            # we share the same linear projection for FM output? 
            # Standard FM for multi-class: each class has its own FM embeddings.
            # That would be (d, 256, K, C) -> too many params.
            # Alternative: FM produces a scalar per class via dot with class-specific vector?
            # Let's do: FM output is (B, K), then multiply by V_fm_out (K, C) -> (B, C).
            # But we don't have V_fm_out in params yet. Add it.

            # Actually, standard multi-class FM: for each class c, have embeddings v_{j,val,c,k}.
            # That's d*256*K*C = 14*256*4*2 = 28672, still fine.
            # Let's restructure: W_fm shape (d, 256, K, C) -> too big for cache?
            # Better: keep W_fm as (d, 256, K) and have a separate V_fm (K, C).
            # Then FM contribution for class c: 0.5 * sum_k [ (sum_j v_{j,k})^2 - sum_j v_{j,k}^2 ] * V_fm[k,c]
            # This is a "shared embedding" FM. Let's do that.

            # We'll add V_fm (K, C) to params.
            pass

    # The above is incomplete; need to restart with proper param layout.
    # Let's redesign cleanly.

if __name__ == "__main__":
    main()
```
```c
/* Placeholder - will provide complete implementation in final answer */
#include <stdio.h>
int main() { return 0; }
```