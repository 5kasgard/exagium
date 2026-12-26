hypothesis
anofeat-logit: injected anomalies (spike/level shift/frequency change) break the local sinusoid, so per-window normalized max first/second differences plus the best sinusoid-fit residual over a fixed frequency grid separate anomalies from clean noisy windows; a Newton-trained L2 logistic regression on these 3 deterministic features classifies. Failure: dev accuracy not clearly above label-linear (~0.96), meaning the features miss the injected anomalies.

python
"""anofeat-logit: anomaly features + logistic regression for the anomaly label task.

Features per window: normalized max first difference, normalized max second
difference, and the minimum sinusoid-fit residual over a fixed frequency grid
relative to signal RMS. An injected spike/shift/chirp breaks the local
sinusoid, so these separate anomalies from clean noisy sinusoids.
Training: Newton's method on L2-regularized logistic regression (deterministic,
no RNG, single thread, stdlib+numpy only)."""
import json
import struct
import sys

import numpy as np

MAGIC = 0x414E4F46
VER = 1
L2 = 1e-3
NEWTON_ITER = 100
NEWTON_TOL = 1e-10
FMIN, FMAX, NGRID = 0.02, 0.49, 32


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n,