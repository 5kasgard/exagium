```hypothesis
Family: ANOM1 anomaly-feature MLP — 15 handcrafted per-window features (max/mean first difference, half-mean shift, range, median deviation, whole-window and lag-1 autocorrelation periodicity, >3sd outlier count, max second difference, half energy difference, half-half correlation, max abs deviation, inter-half dominant-lag difference) driving a tiny 8-unit ReLU MLP exported as float32 tables.
Why: label-linear must infer spikes, level shifts and frequency changes from raw byte positions; this family measures the injected anomaly mechanisms directly, so it should separate anomalies from noisy sinusoids much better at very low inference cost.
Fail condition: dev accuracy is not clearly above label-linear (~0.96), e.g. below ~0.965, or it is not cheaper than an equivalent-accuracy MLP on raw bytes.
```

```python
"""Anomaly-feature table family (ANOM1): handcrafted per-window anomaly
features (spike, level shift, frequency change) plus one small ReLU MLP.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, fixed seed, single thread)
Exports: int32 magic 0x414E4F4D, d=64, H, C=2, nf; float32 mu[nf], sd[nf],
W1[nf][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED = 20270101
H = 8
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
NF = 15
MAGIC = 0x414E4F4D


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def window_features(X):
    v = (X.astype(np.float64) / 255.0) * 8.0 - 4.0
    n = v.shape[0]
    mean = v.mean(axis=1)
    sd = v.std(axis=1)
    d1 = np.abs(np.diff(v, axis=1))
    f = np.empty((n, NF), dtype=np.float64)
    f[:, 0] = mean
    f[:, 1] = sd
    f[:, 2] = d1.max(axis=1)
    f[:, 3] = d1.mean(axis=1)
    f[:, 4] = v.max(axis=1) - v.min(axis=1)
    f[:, 5] = np.abs(v[:, :32].mean(axis=1) - v[:, 32:].mean(axis=1))
    med = np.median(v, axis=1)
    f[:, 6] = np.abs(v - med[:, None]).max(axis=1)
    vv = (v * v).sum(axis=1)
    f[:, 8] = (v[:, 1:] * v[:, :-1]).sum(axis=1) / np.maximum(vv, 1e-12)
    rmax = np.zeros(n, dtype=np.float64)
    for L in range(2, 17):
        r = (v[:, :-L] * v[:, L:]).sum(axis=1) / np.maximum(vv, 1e-12)
        rmax = np.maximum(rmax, r)
    f[:, 7] = rmax
    f[:, 9] = (np.abs(v - mean[:, None]) > 3.0 * np.maximum(sd, 1e-12)[:, None]).sum(axis=1)
    f[:, 10] = np.abs(v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]).max(axis=1)
    e1 = (v[:, :32] ** 2).sum(axis=1)
    e2 = (v[:, 32:] ** 2).sum(axis=1)
    f[:, 11] = np.abs(e1 - e2) / np.maximum(vv, 1e-12)
    a = v[:, :32]
    b = v[:, 32:]
    am = a.mean(axis=1, keepdims=True)
    bm = b.mean(axis=1, keepdims=True)
    num = ((a - am) * (b - bm)).sum(axis=1)
    da = ((a - am) ** 2).sum(axis=1)
    db = ((b - bm) ** 2).sum(axis=1)
    f[:, 12] = num / np.sqrt(np.maximum(da * db, 1e-12))
    f[:, 13] = np.abs(v - mean[:, None]).max(axis=1)
    la = np.empty((n, 15), dtype=np.float64)
    lb = np.empty((n, 15), dtype=np.float64)
    aa = (a * a).sum(axis=1)
    bb = (b * b).sum(axis=1)
    for t, L in enumerate(range(2, 17)):
        la[:, t] = (a[:, :-L] * a[:, L:]).sum(axis=1) / np.maximum(aa, 1e-12)
        lb[:, t] = (b[:, :-L] * b[:, L:]).sum(axis=1) / np.maximum(bb, 1e-12)
    f[:, 14] = np.abs(la.argmax(axis=1) - lb.argmax(axis=1)).astype(np.float64)
    return f


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = int(card["classes"])
    d = int(card["input"]["bytes"])
    if d != 64:
        raise SystemExit("expected 64-byte windows")
    F = window_features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1.0, 1.0, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, dtype=np.float32)
    W2 = (rng.uniform(-1.0, 