```hypothesis
Family: label-mlp32 (one-hidden-layer MLP with 32 ReLU units, per-byte lookup tables for fast inference).
Why: Optdigits has 64 ordinal pixel features; a small MLP captures non-linear interactions that linear models miss, and 32 units balance accuracy and CPU cost. The per-byte lookup tables make inference ~2x label-linear cost but should reach ~97.5% dev accuracy.
Failure: If dev accuracy <= 96.5% (label-linear level) or instructions/item exceed 15000.
```

```python
"""label-mlp32: one-hidden-layer MLP with 32 ReLU units, per-byte lookup tables.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy."""
import json, math, struct, sys

import numpy as np

# Hyperparameters
H = 32
SEED = 1
LR = 1e-3
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Compute mean and std per feature (ordinal)
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0

    # Normalize
    Z = ((X - mean) / std).astype(np.float32)  # (n, d)

    n = Z.shape[0]

    # Initialize weights
    # He initialization for ReLU: W1 ~ N(0, sqrt(2/d))
    W1 = (rng.normal(0, math.sqrt(2.0 / d), (H, d))).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    # Xavier for output (linear): W2 ~ N(0, sqrt(2/H))
    W2 = (rng.normal(0, math.sqrt(2.0 / H), (C, H))).astype(np.float32)
    b2 = np.zeros(C, np.float32)

    params = [W1, b1, W2, b2]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    # Training loop
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]  # (B, d)
            yy = y[idx]  # (B,)

            # Forward
            a = z @ W1.T + b1  # (B, H)
            h = np.maximum(a, 0)  # ReLU
            logits = h @ W2.T + b2  # (B, C)

            # Softmax cross-entropy gradient
            logits_max = logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)  # (B, C)
            probs[np.arange(len(yy)), yy] -= 1.0
            grad_logits = probs / len(yy)  # (B, C)

            # Backprop
            grad_W2 = grad_logits.T @ h + L2 * W2  # (C, H)
            grad_b2 = grad_logits.sum(axis=0)       # (C,)
            grad_h = grad_logits @ W2               # (B, H)
            grad_a = grad_h * (a > 0)               # (B, H)
            grad_W1 = grad_a.T @ z + L2 * W1        # (H, d)
            grad_b1 = grad_a.sum(axis=0)            # (H,)

            grads = [grad_W1, grad_b1, grad_W2, grad_b2]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # After training, build lookup tables T[d][256][H]
    # T[j][v][h] = ((v - mean_j) / std_j) * W1[h, j]
    T = np.zeros((d, 256, H), dtype=np.float32)
    for j in range(d):
        scale = 1.0 / std[j]
        offset = -mean[j] / std[j]
        vals = (np.arange(256, dtype=np.float32) * scale + offset)[:, None]  # (256, 1)
        T[j] = vals * W1[:, j].astype(np.float32)  # (256, H) via broadcasting

    # Flatten T to (d, 256, H) in C order (j, v, h)
    T_flat = T.reshape(-1)

    # Pack weights.bin
    # Magic: 0x4D4C5031 ("MLP1")
    magic = 0x4D4C5031
    # Header: magic, d, H, C
    header = struct.pack("<4i", magic, d, H, C)
    # Data: T_flat (float32), b1 (H), W2 (C*H), b2 (C)
    data = header + T_flat.astype("<f4").tobytes() + b1.astype("<f4").tobytes() + W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(data)

if __name__ == "__main__":
    main()
```

```c
/* label-mlp32: one-hidden-layer MLP with 32 ReLU units, per-byte lookup tables.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class. */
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
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = buf[*pos] | buf[*pos + 1] << 8 | buf[*pos + 2] << 16 | (uint32_t)buf[*pos + 3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x4D4C5031) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    // Expected size: 16 + 4*(d*256*H + H + C*H + C)
    long expected = 16 + 4L * ((long)d * 256 * H + H + (long)C * H + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * H;
    const float *W2 = b1 + H;
    const float *b2 = W2 + (long)C * H;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * H);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // acc = b1
        memcpy(acc, b1, H * sizeof(float));
        // Add contributions from each feature
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * H;
            for (int h = 0; h < H; h++) acc[h] += tj[h];
        }
        // ReLU
        for (int h = 0; h < H; h++) if (acc[h] < 0.0f) acc[h] = 0.0f;
        // Output layer: scores = b2 + acc @ W2^T  (W2 is C x H row-major)
        for (int c = 0; c < C; c++) {
            float sum = b2[c];
            const float *w2c = W2 + (long)c * H;
            for (int h = 0; h < H; h++) sum += acc[h] * w2c[h];
            scores[c] = sum;
        }
        // Argmax (first max wins)
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```