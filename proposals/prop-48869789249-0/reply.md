```hypothesis
label-quad: per-pixel quadratic (degree-2 polynomial) folded into the table-family lookup. Captures non-monotonic stroke-intensity effects (e.g., optimal ink density) that linear z-scoring misses. At 2× linear feature count (128 vs 64), inference stays in the same table format (~800 ns/item), so it should beat 0.9613. If dev accuracy ≤ 0.962, quadratic terms add no discriminative value.
```
```python
import json, math, struct, sys
import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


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
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Quadratic features per pixel: [x, x^2]
    X_f = X.astype(np.float64)
    X_sq = (X_f * X_f).astype(np.float64)
    Z = np.concatenate([X_f, X_sq], axis=1)  # (n, 128)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Z = ((Z - mu) / sd).astype(np.float32)
    k = Z.shape[1]

    # Linear model on 128 features
    W1 = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(C, np.float32)
    params = [W1, b1]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + L2 * W1, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Fold into per-byte lookup table T[j][v][c]
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        w_lin = W1[2*j] / sd[2*j]
        w_quad = W1[2*j+1] / sd[2*j+1]
        const_lin = -W1[2*j] * mu[2*j] / sd[2*j]
        const_quad = -W1[2*j+1] * mu[2*j+1] / sd[2*j+1]
        for v in range(256):
            T[j, v] = w_lin * v + w_quad * (v * v) + const_lin + const_quad

    # Export table-family format (H=0)
    out = struct.pack("<4i", 0x54424C31, d, 0, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write