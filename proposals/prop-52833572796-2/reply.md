```hypothesis
anofeat-mlp: 1-hidden-layer MLP (16 ReLU units) on 5 engineered temporal features per 64-sample window (raw, 1st diff, 2nd diff, MA4, diff-MA4 = 320 dimensions). Features directly target spike, level-shift, and frequency-change anomalies in noisy sinusoids. Per-position min/max quantization to 0..255 and baked-in z-scored lookup tables keep inference fast (no feature normalization at runtime). Expects >0.975 dev accuracy (beats label-linear 0.9695 and featlog 0.9795); if ≤0.970, the feature set misses key signatures.
```
```python
"""anofeat-mlp: MLP on engineered temporal features for anomaly detection.
Features (5x64=320): raw, diff1, diff2, ma4, diff_ma4. Quantized per-position via min/max.
Per-position lookup tables (z-scored quantized values * weights). Adam, L2, deterministic.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, math, struct, sys
import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x464F4E41
D_RAW = 64
N_FEAT = 5
FEAT_LEN = 64
D = N_FEAT * FEAT_LEN

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def compute_features(X):
    n = X.shape[0]
    f = np.zeros((n, D), dtype=np.float32)
    x = X.astype(np.float32)
    f[:, 0:64] = x
    f[:, 64:127] = x[:, 1:] - x[:, :-1]
    d1 = f[:, 64:128]
    f[:, 128:190] = d1[:, 1:] - d1[:, :-1]
    for i in