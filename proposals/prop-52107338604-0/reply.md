```hypothesis
label-anom: model each 64-byte window as a noisy sinusoid plus DC, score the residual after the best-sinusoid projection plus half-window inconsistency features, and classify with a small logistic regression. Normal windows are self-similar sinusoids, so their residual is small; injected spikes, level shifts and frequency changes create large residuals that a byte-wise linear table (which cannot adapt to a window's phase or frequency) cannot capture reliably. Expected: dev accuracy clearly above majority (~0.90) and above label-linear; failure: dev accuracy <= 0.90 or no improvement over label-linear at comparable cost.
```

```python
"""label-anom: sinusoid-residual anomaly detector for fixed 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 202701)

Normal windows are noisy sinusoids; projecting each window onto its best
sinusoid + DC leaves only noise, while injected spikes, level shifts and
frequency changes leave large residuals. Features (residual fraction, tonality,
max first difference, half-mean shift, half-bin frequency change, max pointwise
deviation from the fit) are standardized and classified by a small logistic
regression (Adam, fixed seed). The decision threshold is chosen on the card's
tuning split (last 20% of train.in); final weights are trained on all of train.
"""
import json, struct, sys

import numpy as np

SEED = 202701
NFEAT = 6
LR = 5e-2
L2 = 1e-3
BATCH = 64
EPOCHS = 3000
B1, B2, EPS = 0.9, 0.999, 1e-8


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Z):
    n = Z.shape[0]
    t = np.arange(64, dtype=np.float64)
    F = np.arange(1, 32, dtype=np.float64) / 64.0
    PH = 2.0 * np.pi * np.outer(F, t)
    ST = np.sin(PH)
    CT = np.cos(PH)
    mean = Z.mean(axis=1)
    Zc = Z - mean[:, None]
    total = (Zc * Zc).sum(axis=1)
    S = Zc @ ST.T
    C = Zc @ CT.T
    E = (S * S + C * C) / 32.0
    best = E.argmax(axis=1)
    eb = E[np.arange(n), best]
    resid = total - eb
    resid_frac = resid / (total + 1e-9)
    tonality = eb / (total + 1e-9)
    spike = np.abs(np.diff(Z, axis=1)).max(axis=1)
    shift = np.abs(Z[:, 32:].mean(axis=1) - Z[:, :32].mean(axis=1))

    def best_bin(Zh):
        m = Zh.mean(axis=1, keepdims=True)
        Zc2 = Zh