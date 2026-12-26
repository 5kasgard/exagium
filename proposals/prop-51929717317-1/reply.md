```hypothesis
label-resid: a window-level residual/difference scorer feeding a tiny logistic-regression head.
The anomalies are injected local deviations (spike, level shift, frequency change); these create
large local residuals and first-difference outliers that a position-independent linear byte model
(label-linear) cannot localize well. Features are computed purely from each 64-byte window
(medians/MAD, neighbor residuals, half-mean shift, high-frequency energy ratio) and the head is
trained by deterministic IRLS (no RNG, single thread). Falsifying result: dev accuracy not clearly
above the majority baseline (~89.5%) or not better than label-linear (target: mid-90s+).
```

```python
"""label-resid: window residual/difference scorer + logistic-regression head.
Deterministic (no RNG, single thread). Features are computed purely from each
64-byte window, so weights store only feature means/scales and the head.
Trains by IRLS with fixed iterations. Magic 0x52455349."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS",
           "VECLIB_MAXIMUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ.setdefault(_v, "1")
import json, struct, sys
import numpy as np

MAGIC = 0x52455349
D = 64
RAD = 2
ITER = 200
LAM = 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def featurize(X):
    n = X.shape[0]
    d1 = X[:, 1:] - X[:, :-1]
    med1 = np.median(d1, axis=1)
    mad1 = np.median(np.abs(d1 - med1[:, None]), axis=1)
    s1 = mad1 * 1.4826
    s1[s1 < 1e-6] = 1e-6
    nd1 = (d1 - med1[:, None]) / s1[:, None]
    abs1 = np.abs(nd1)
    F = np.empty((n, 16), dtype=np.float64)
    F[:, 0] = nd1.max(axis=1)
    F[:, 1] = nd1.min(axis=1)
    F[:, 2] = abs1.max(axis=1)
    F[:, 3] = (abs1 > 2.0).mean(axis=1)
    F[:, 4] = (abs1 > 3.0).mean(axis=1)
    F[:, 5] = (nd1 * nd1).mean(axis=1)
    resid = np.empty_like(X)
    for j in range(D):
        a = j - RAD
        if a < 0:
            a = 0
        b = j + RAD + 1
        if b > D:
            b = D
        idx = np.concatenate([np.arange(a, j), np.arange(j + 1, b)])
        resid[:, j] = X[:, j] - X[:, idx].mean(axis=1)
    madr = np.median(np.abs(resid), axis=1)
    sr = madr * 1.4826
    sr[sr < 1e-6] = 1e-6
    nr = resid / sr[:, None]
    absr = np.abs(nr)
    F[:, 6] = nr.max(axis=1)
    F[:, 7] = nr.min(axis=1)
    F[:, 8] = absr.max(axis=1)
    F[:, 9] = (absr > 2.5).mean(axis=1)
    F[:, 10] = (absr > 4.0).mean(axis=1)
    F[:, 11] = np.sort(absr, axis=1)[:, -3:].sum(axis=1)
    mf = X.mean(axis=1)
    sf = X.std(axis=1)
    sf[sf < 1e-6] = 1e-6
    F[:, 12] = (X[:, :32].mean(axis=1) - X[:, 32:].mean(axis=1)) / sf
    F[:, 13] = sf
    e1 = (d1 * d1).sum(axis=1)
    d2 = X[:, 2:] - X[:, :-2]
    e2 = (d2 * d2).sum(axis=1)
    F[:, 14] = e1 / (e2 + 1e-6)
   