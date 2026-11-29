```hypothesis
Factorization Machine (label-fm) with k=4 factors learns pairwise feature interactions via low-rank factorization. On Adult's mixed ordinal/categorical features (pre-quantized to bytes), FM captures non-linearities that linear models miss, while staying faster than GBDT/MLP. Expected: dev accuracy >0.8524 (label-linear) at ~2500 Ir/item (near label-mlp16 speed). Failure if accuracy ≤0.8524 or Ir/item ≥3000.
```
```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D31, d, k, C; float32 bias, linear[d*256], factor[d*256*k]."""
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "FM binary only"
    rng = np.random.default_rng(SEED)

    # params: bias, linear[d,256], factor[d,256,k]
    bias = np.float32(0.0)
    linear = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    factor = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros