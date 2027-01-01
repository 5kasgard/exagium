```hypothesis
Family: label-dctmlp. Uses fixed orthonormal DCT-II to extract 32 frequency features (16 low + 16 high) from the 64-sample windows, then a 32-unit ReLU MLP. The DCT+MLP first layer is compiled into per-byte lookup tables for fast inference. DCT matches the sinusoidal structure: level shifts affect DC, frequency changes move spectral peaks, spikes excite high frequencies. If dev accuracy <= label-linear (~0.97), the inductive bias doesn't help or the MLP is too small.
```
```python
import json, math, struct, sys

import numpy as np

H = 32
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_dct(N=64):
    n = np.arange(N) + 0.5
    k = np.arange(N).reshape(-1, 1)
    dct = np.cos(np.pi * k * n / N)
    dct[0] *= 1.0 / np.sqrt(N)
    dct[1:] *= np.sqrt(2.0 / N)
    return dct.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    scale = 8.0 / 255.0
    offset = -4.0
    X_phys = X_bytes.astype(np.float32) * scale + offset

    dct = build_dct(64)
    sel = np.concatenate([np.arange(16), np.arange(48, 64)])
    dct_sel = dct[sel]
    Z = X_phys @ dct_sel.T

    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (32, H)) * math.sqrt(6.0 / 32)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            h = np.maximum(a, 0)
            logits = h @ W2 + b2
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            g = (probs / len(yy)).astype(np.float32)
            grad_W2 = h.T @ g + L2 * W2
            grad_b2 = g.sum(0)
            gh = g @ W2.T * (a > 0)
            grad_W1 = z.T @ gh + L2 * W1
            grad_b1 = gh.sum(0)
            grads = [grad_W1, grad_b1, grad_W2, grad_b2]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    W_combined = dct_sel.T @ W1
    v_vals = np.arange(256, dtype=np.float32) * scale + offset
    T = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        T[j] = np.outer(v_vals, W_combined[j])

    magic = 0x4443544D
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes()
    out += b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dctmlp: DCT features + 1-hidden-layer MLP for anomaly detection.
 * ./infer weights.bin in.rec N */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t