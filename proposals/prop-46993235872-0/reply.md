```hypothesis
Family: label-fms (Factorization Machine with Shared latent factors).
Why: Optdigits 8x8 pixels exhibit strong local correlations (strokes, loops); a degree-2 FM captures pairwise interactions. Sharing the 64×4 latent embedding V across classes keeps params small (~1.2k), while class-specific 4×4 matrices A adapt the interaction geometry per digit. Inference computes a shared 4-dim projection h=Vᵀx then per-class quadratic form hᵀM_c h (M_c=A_cA_cᵀ), costing ~3500 flops (2.7× linear) – faster than mlp16 (8685 Ir/item) while modelling interactions linear models miss.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 10000.
```

```python
"""Factorization Machine with Shared latent factors for label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D5331, d, K, C; float32 mean[d], inv_std[d], V[d][K], A[C][K][K], W[C][d], w0[C]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    d, C = card["input"]["bytes"], card["classes"]

    # Per-feature z-score normalization
    mean = X.mean(axis