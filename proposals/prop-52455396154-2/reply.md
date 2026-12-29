```hypothesis
label-lcn: a tiny 1-D convolutional network (weight-sharing filters, ReLU, global max pool, linear argmax) on per-position z-scored bytes. Shared conv filters detect a spike or step anywhere in the window via max pooling, whereas label-linear needs a separate weight per byte position, so this should generalize better on the sparse strong anomalies and still be cheap to run. If dev accuracy is not clearly above label-linear, the family does not work here.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 202701
K = 9
F = 16
LR = 1e-3
L2 = 1e-4
BATCH = 64
EPOCHS = 200
MAGIC = 0x434E5631

def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = int(card["input"]["bytes"])
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64).reshape(-1)
    n = X.shape[0]
    C = int(card["classes"])
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd < 1e-6] = 1.0
    Z = ((X.astype(np.float64) - mu[None, :]) / sd[None, :]).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1.0, 1.0, (F, K)) * math.sqrt(2.0 / K)).astype(np.float32)
    b1 = np.zeros(F, dtype=np.float32)
    W2 = (rng.uniform(-1.0, 1.0, (F, C)) * math.sqrt(2.0 / F)).astype(np.float32)
    b2 = np.zeros(C, dtype=np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0
    T = d - K + 1
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]
            yy = y[idx]
            Bz = z.shape[0]
            out = np.zeros((Bz, T, F), dtype=np.float32)
            for kk in range(K):
                out += z[:, kk:kk + T, None] * W1[None, :, kk]
            out += b1[None, None, :]
            h = np.maximum(out, 0.0)
            max_idx = h.argmax(axis=1)
            feat = h[np.arange(Bz)[:, None], max_idx, np.arange(F)[None, :]]
            logits = feat @ W2 + b2
            logits = logits - logits.max(axis=1, keepdims=True)
            P = np.exp(logits)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(Bz), yy] -= 1.0
            P = (P / Bz).astype(np.float32)
            gW2 = feat.T @ P + L2 * W2
            gb2 = P.sum(axis=0)
            gfeat = P @ W2.T
            gh = np.zeros_like(h)
            gh[np.arange(Bz)[:, None], max_idx, np.arange(F)[None, :]] = gfeat
            gh = gh * (out > 0.0)
            gb1 = gh.sum(axis=(0, 1))
            gW1 = np.zeros_like(W1)
            for kk in range(K):
                gW1[:, kk] = (z[:, kk:kk + T, None] * gh).sum(axis=(0, 1))
            gW1 += L2 * W1
            grads = [gW1, gb1, gW2, gb2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m[...] = m * beta1 + (1.0 - beta1) * gr
                v[...] = v * beta2 + (1.0 - beta2) * gr * gr
