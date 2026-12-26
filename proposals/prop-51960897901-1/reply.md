```hypothesis
anomfeat-lr: logistic regression on 9 standardized per-window anomaly features (mean, std, max deviation/sd, max and mean first difference, half-window level shift, zero crossings, lag-1 autocorrelation, diff/signal energy). Spikes (+-8 sd) and level shifts (+6 sd) are far above the noise and frequency changes break sinusoid smoothness, so these features should separate the classes much better than raw bytes (label-linear, 0.9595 dev). lr/L2/epochs are picked on the last 20% of train.in, then fit on all train. Expect dev accuracy >= 0.98 at very low inference cost; failure is dev accuracy <= 0.96 or non-identical weights across runs.
```

```python
"""anomfeat-lr: logistic regression on handcrafted per-window anomaly features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed, single thread)
Features: mean, std, max |dev|/sd, max |first-diff|, mean |first-diff|,
half-window level shift/sd, zero crossings, lag-1 autocorrelation,
diff-energy / signal energy.  Standardized with train mean/sd, then a
binary logistic regression (Adam, L2).  lr/L2/epochs are chosen on the
card's tuning split (last 20% of train.in, file order); final fit uses all
of train.in.  Weights: int32 magic 0x414E4F46, version, d, nfeat; float64
mu[nfeat], sigma[nfeat], W[nfeat], b.  Predict class 1 iff
W·((f-mu)/sigma) + b >= 0."""
import json, math, struct, sys

import numpy as np

SEED = 20270815
MAGIC = 0x414E4F46
BATCH = 256
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n, d) uint8 -> (n, 9) float64 anomaly features
    x = X.astype(np.float64)
    d = x.shape[1]
    mean = x.mean(axis=1, keepdims=True)
    dev = x - mean
    ss = (dev * dev).sum(axis=1, keepdims=True)
    sd = np.sqrt(ss / d)
    safe = sd + 1e-9
    f0 = mean
    f1 = sd
    f2 = np.max(np.abs(dev), axis=1, keepdims=True) / safe
    d1 = np.diff(x, axis=1)
    ad = np.abs(d1)
    f3 = np.max(ad, axis=1, keepdims=True)
    f4 = ad.mean(axis=1, keepdims=True)
    h = d // 2
    f5 = (np.abs(x[:, :h].mean(axis=1, keepdims=True)
                 - x[:, h:].mean(axis=1, keepdims=True)) / safe)
    f6 = ((dev[:, :-1] * dev[:, 1:]) < 0).sum(axis=1, keepdims=True).astype(np.float64)
    f7 = (dev[:, :-1] * dev[:, 1:]).sum(axis=1, keepdims=True) / (ss + 1e-9)
    f8 = (d1 * d1).sum(axis