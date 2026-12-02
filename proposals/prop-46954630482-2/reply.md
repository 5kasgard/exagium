```hypothesis
Family: label-fm (Factorization Machine). Adult's 14 tabular features (6 ordinal, 8 categorical) likely have predictive pairwise interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FM adds a low-rank interaction term per class with latent dim 8, keeping inference at ~O(d·FM_DIM) ≈ 112 FMA/item — far cheaper than GBDT (7570 Ir/item) or MLP (2325 Ir/item). If dev accuracy ≤ 0.8524 (linear) or Ir/item ≥ 2325 (mlp16), the family fails its cost/accuracy target.
```
```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: ordinal z-scored, categorical one-hot over training values.
FM with latent dimension FM_DIM. Adam lr 1e-2, L2 1e-4, minibatch 64, epochs min(100, ceil(600000/n)).
Exported as per-byte lookup tables: int32 magic 0x464D3130, d, FM_DIM, C; float32 T_lin[d][256][C], T_lat[d][256][FM_DIM][C], bias[C]."""
import json, math, struct, sys

import numpy as np

FM_DIM = 8
SEED, LR, L2, L2_LAT, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    enc = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            enc.append(((np.arange(256) - mu) / sd)[:, None])
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)))
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)

    Z_list =