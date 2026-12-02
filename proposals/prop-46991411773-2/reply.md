```hypothesis
Factorization Machine (FM) with rank-8 pairwise interactions: adds feature cross terms via low-rank factorization, capturing non-linearities missing in label-linear. Adult tabular data has known interactions (e.g., education×occupation). FM inference is O(d*k) ~ 14*8=112 multiply-adds per item, far cheaper than MLP/GBDT. Expect dev accuracy >0.8524 (label-linear) and Ir/item <2000. Failure if accuracy <=0.8524 or Ir/item >3000.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100
K_CANDIDATES = [4, 8, 16]

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i+4:i+4+k])
        i += 4 + k
    return out

def build_feature_maps(X, types):
    d = X.shape[1]
    mu = np.zeros(d, dtype=np.float64)
    sd = np.ones(d, dtype=np.float64)
    ordinal_idx = {}
    cat_maps = {}
    F = 0
    for j, t in enumerate(types):
        if t == "ordinal":
            v = X[:, j].astype(np.float64)
            mu[j] = v.mean()
            sd[j] = v.std() or 1.0
            ordinal_idx[j] = F
            F += 1
        else:
            vals = np.unique(X[:, j])
            cmap = np.full(256, -1, dtype=np.int32)
            for c in vals:
                cmap[c] = F
                F += 1
            cat_maps[j] = cmap
    return ordinal_idx, cat_maps, mu, sd, F

def train_fm(X_tr, y_tr, ordinal_idx, cat_maps, mu, sd, F, k, types, rng):
    d = X_tr.shape[1]
    w = rng.normal(0, 0.01, size=F).astype(np.float32)
    V = rng.normal(0, 0.01, size=(F, k)).astype(np.float32)
    bias = np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    m_b, v_b = 0.0, 0.0
    t_step = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    n_tr = X_tr.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n_tr))
    for epoch in range(epochs):
        order = rng.permutation(n_tr)
        for s in range(0, n_tr, BATCH):
            idx = order[s:s+BATCH]
            xb = X_tr[idx]
            yb = y_tr[idx]
            bs = len(yb)
            linear_part = np.full(bs, bias, dtype=np.float32)
            factor_sum = np.zeros((bs, k), dtype=np.float32)
            factor_sq_sum = np.zeros((bs, k), dtype=np.float32)
            for j in range(d):
                byte_vals = xb[:, j]
                if types[j] == "ordinal":
                    f = ordinal_idx[j]
                    x_vals = (byte_vals.astype(np.float32) - mu[j]) / sd[j]
                    linear_part += w[f] * x_vals
                    for fk in range(k):
                        vf = V[f, fk]
                        factor_sum[:, fk] += vf * x_vals
                        factor_sq_sum[:, fk] += (vf * x_vals) ** 2
                else:
                    cmap = cat_maps[j]
                    f_indices = cmap[byte_vals]
                    mask = f_indices >= 0
                    if not mask.any():
                        continue
                    linear_part[mask] += w[f_indices[mask]]
                    for fk in range(k):
                        vf = V[f_indices[mask], fk]
                        factor_sum[mask, fk] += vf
                        factor_sq_sum[mask, fk] += vf ** 2
            interaction = 0.5 * (np.sum(factor_sum ** 2, axis=1) - np.sum(factor_sq_sum, axis=1))
            scores = linear_part + interaction
            p = 1.0 / (1.0 + np.exp(-scores))
            grad_score = (p - yb).astype(np.float32)
            grad_w = np.zeros(F, dtype=np.float32)
            grad_V = np.zeros((F, k), dtype=np.float32)
            grad_bias = np.sum(grad_score)
            for j in range(d):
                byte_vals = xb[:, j]
                if types[j] == "ordinal":
                    f = ordinal_idx[j]
                    x_vals = (byte_vals.astype(np.float32) - mu[j]) / sd[j]
                    grad_w[f] += np.sum(grad_score * x_vals)
                    for fk in range(k):
                        S_f = factor_sum[:, fk]
                        v_if = V[f, fk]
                        grad_V[f, fk] += np.sum(grad_score * (S_f * x_vals - v_if * x_vals * x_vals))
                else:
                    cmap = cat_maps[j]
                    f_indices = cmap[byte_vals]
                    mask = f_indices >= 0
                    if not mask.any():
                        continue
                    grad_w[f_indices[mask]] += grad_score[mask]
                    for fk in range(k):
                        S_f = factor_sum[mask, fk]
                        v_if = V[f_indices[mask], fk]
                        grad_V[f_indices[mask], fk] += grad_score[mask] * (S_f - v_if)
            grad_w += L2 * w
            grad_V += L2 * V
            t_step += 1
            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * grad_w * grad_w
            m_w_hat