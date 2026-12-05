```hypothesis
Family: label-fm (Factorization Machine with per-feature-value embeddings).
Why: Adult income has strong feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FM captures pairwise interactions via low-rank factor vectors (K=4) with only ~36K parameters, adding ~260 ops/item over linear's 28 ops.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 5000, the factor interactions aren't helping enough for their cost.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
K = 4
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 30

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
    types = card["input"]["types"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Build factor index mapping
    factor_idx_table = np.full((d, 256), -1, dtype=np.int32)
    factor_val_table = np.zeros((d, 256), dtype=np.float32)
    ord_mu = np.zeros(d, dtype=np.float64)
    ord_sd = np.ones(d, dtype=np.float64)
    cat_maps = []
    F = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu, sd = v.mean(), v.std() or 1.0
            ord_mu[j], ord_sd[j] = mu, sd
            factor_idx_table[j, :] = F
            factor_val_table[j, :] = (np.arange(256) - mu) / sd
            cat_maps.append(None)
            F += 1
        else:
            vals = np.unique(X[:, j])
            vals = vals[vals != 255]
            mapping = {int(v): F + i for i, v in enumerate(vals)}
            for v, idx in mapping.items():
                factor_idx_table[j, v] = idx
                factor_val_table[j, v] = 1.0
            cat_maps.append(mapping)
            F += len(vals)

    # Initialize parameters
    W_lin = (rng.uniform(-0.01, 0.01, (F, C))).astype(np.float32)
    V_fac = (rng.uniform(-0.01, 0.01, (F, C, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V_fac), np.zeros_like(V_fac)
    m_b, v_b = np.zeros_like(bias), np.zeros_like(bias)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            # Forward
            linear_score = np.tile(bias, (B, 1))
            sum_v = np.zeros((B, C, K), dtype=np.float32)
            sum_sq = np.zeros((B, C), dtype=np.float32)

            for j in range(d):
                f_idx = factor_idx_table[j, xb[:, j]]
                f_val = factor_val_table[j, xb[:, j]]
                mask = f_idx >= 0
                if not np.any(mask):
                    continue
                active_idx = f_idx[mask]
                active_val = f_val[mask]
                for c in range(C):
                    linear_score[mask, c] += active_val * W_lin[active_idx, c]
                    vecs = V_fac[active_idx, c, :] *