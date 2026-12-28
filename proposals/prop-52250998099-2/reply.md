```hypothesis
label-resid: 12 robust per-window statistics (mean, sd, max, min, median, max adjacent diff, sum-squared diff, lag-1/2/4/8 autocorrelation, outlier count) fed to L2-regularized logistic regression. Spikes, level shifts, and frequency changes push these features far from the smooth-sinusoid norm, so a linear separator here should exceed per-byte label-linear; the 12-feature model is also far cheaper per item. Tuning (lr, l2) is done on the card's tuning split (last 20% of train.in in file order), then retrained on all train. Failure: dev accuracy more than ~1 point below label-linear.
```

```python
"""label-resid: robust window statistics + regularized logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (stdlib+numpy, deterministic)
Computes 12 per-window features, standardizes them, fits binary logistic regression by
full-batch gradient descent. Hyperparameters (lr, l2) are chosen on the card's tuning
split (last 20% of train.in in file order); the chosen setting is retrained on all train.
Exports: int32 magic(0x52455349), d, nfeat, version; double mean[nfeat], std[nfeat], w[nfeat], b."""
import json
import struct
import sys

import numpy as np

MAGIC = 0x52455349
NFEAT = 12


def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        if i + 4 > len(data):
            raise ValueError("truncated record header in %s" % path)
        (k,) = struct.unpack_from("<I", data, i)
        if i + 4 + k > len(data):
            raise ValueError("truncated record body in %s" % path)
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    b = X
    n, L = b.shape
    mu = b.mean(axis=1, keepdims=True)
    sd = b.std(axis=1, keepdims=True)
    mx = b.max(axis=1, keepdims=True)
    mn = b.min(axis=1, keepdims=True)
    s = np.sort(b, axis=1)
    mh = L // 2
    med = (s[:, mh - 1:mh] + s[:, mh:mh + 1]) / 2.0
    d = np.diff(b, axis=1)
    maxdiff = np.abs(d).max(axis=1, keepdims=True)
    sumdiff2 = (d * d).sum(axis=1, keepdims=True)
    centered = b - mu
    denom = (centered * centered).sum(axis=1, keepdims=True)

    def ac(lag):
        num = (centered[:, lag:] * centered[:, :L - lag]).sum(axis=1, keepdims=True)
