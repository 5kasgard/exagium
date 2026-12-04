```hypothesis
Family: label-cnn1 (single-layer CNN on 8×8 grid).
Why: Optdigits are 8×8 images; a 3×3 convolution with 8 filters captures local stroke patterns, followed by global average pooling and a linear layer. This exploits spatial structure with only ~170 trainable params and ~5k ops/item, matching label-linear's speed but with vision-appropriate inductive bias.
Failure: If dev accuracy ≤ label-linear (0.961), the spatial prior does not help on this pixel-count representation.
```
```python
"""label-cnn1: tiny 1-layer CNN for 8x8 optdigits.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
SEED = 1
LR = 3e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
F = 8          # number of conv filters
K = 3          # kernel size
PAD = 1        # padding to keep 8x8
STRIDE = 1
C = 10         # classes

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    # Load data
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    n = len(X_bytes)
    d = card["input"]["bytes"]  # 64
    assert d == 64
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    assert y.shape[0] == n

    # Per-pixel normalization (mean, std) on all training data
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    inv_sd = 1.0 / sd

    # Normalize to float32
    Z = (X.astype(np.float32) - mu) * inv_sd  # (n, 64)
    Z = Z.reshape(n, 8, 8)  # (n, 8, 8)

    # Initialize parameters
    rng = np.random.default_rng(SEED)
    # Conv weights: (F, K, K)
    conv_w = rng.normal(0, math.sqrt(2.0 / (K*K)), size=(F, K, K)).astype(np.float32)
    conv_b = np.zeros(F, dtype=np.float32)
    # FC weights: (C, F)
    fc_w = rng.normal(0, math.sqrt(2.0 / F), size=(C, F)).astype(np.float32)
    fc_b = np.zeros(C, dtype=np.float32)

    # Pack params for Adam
    params = [conv_w, conv_b, fc_w, fc_b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            z = Z[idx]  # (b, 8, 8)
            yy = y[idx]
            b = z.shape[0]

            # Forward pass
            # Pad: (b, 10, 10)
            zp = np.pad(z, ((0,0),(PAD,PAD),(PAD,PAD)), mode='constant')
            # Conv output: (b, F, 8, 8)
            conv_out = np.zeros((b, F, 8, 8), dtype=np.float32)
            for f in range(F):
                w = conv_w[f]  # (3,3)
                for di in range(K):
                    for dj in range(K):
                        conv_out[:, f] += zp[:, di:di+8, dj:dj+8] * w[di, dj]
                conv_out[:, f] += conv_b[f]
            # ReLU
            h = np.maximum(conv_out, 0)
            # Global average pool: (b, F)
            pool = h.mean(axis=(2,3))
            # Linear
            scores = pool @ fc_w.T + fc_b  # (b, C)

            # Softmax + cross-entropy gradient
            scores_max = scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores - scores_max)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            grad_scores = probs
            grad_scores[np.arange(b), yy] -= 1.0
            grad_scores /= b

            # Backward pass
            grad_fc_w = grad_scores.T @ pool + L2 * fc_w
            grad_fc_b = grad_scores.sum(axis=0)
            grad_pool = grad_scores @ fc_w
            grad_h = grad_pool[:, :, None, None] / (8*8)
            grad_conv_out = grad_h * (conv_out > 0)

            grad_conv_w = np.zeros_like(conv_w)
            grad_conv_b = np.zeros_like(conv_b)
            for f in range(F):
                grad_conv_b[f] = grad_conv_out[:, f].sum()
                for di in range(K):
                    for dj in range(K):
                        grad_conv_w[f, di, dj] = np.sum(grad_conv_out[:, f] * zp[:, di:di+8, dj:dj+8])
            grad_conv_w += L2 * conv_w

            grads = [grad_conv_w, grad_conv_b, grad_fc_w, grad_fc_b]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    # Format: magic, d, C, F, K (5 int32)
    # then mu[64], inv_sd[64] (float32)
    # then conv_w[F][K][K], conv_b[F], fc_w[C][F], fc_b[C] (float32)
    magic = 0x434E4E31  # "CNN1" little-endian
    out = struct.pack("<5i", magic, d, C, F, K)
    out += mu.astype("<f4").tobytes()
    out += inv_sd.astype("<f4").tobytes()
    out += conv_w.astype("<f4").tobytes()
    out += conv_b.astype("<f4").tobytes()
    out += fc_w.astype("<f4").tobytes()
    out += fc_b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-cnn1 inference: ./infer weights.bin in.rec N
 * Input: 64-byte records (8x8 row-major). Output: 1-byte class per record. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (