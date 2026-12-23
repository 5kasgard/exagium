```hypothesis
The DCT-linear family projects each 64-sample window onto its first K discrete cosine coefficients, capturing the sinusoidal structure of normal windows. Anomalies (spikes, level shifts, frequency changes) perturb these low-frequency coefficients in a linearly separable way. A logistic regression on the first 16 DCT coefficients should exceed label-linear's dev accuracy because label-linear treats each byte independently, ignoring temporal coherence. If dev accuracy does not improve over label-linear, the hypothesis fails.
```

```python
"""DCT-linear family for anomaly detection: project 64-byte windows onto first K DCT coefficients,
then train a linear classifier. Hyperparameters (K, L2) chosen on last 20% of train.in.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 3e-3, 1e-4, 64, 600000, 100
# Hyperparameter grid for tuning split
K_CHOICES = [8, 16, 32]
L2_CHOICES = [1e-4, 1e-3]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_matrix(N, K):
    """Orthonormal DCT-II matrix of shape (K, N)."""
    n = np.arange(N, dtype=np.float64)
    k = np.arange(K, dtype=np.float64)[:, None]
    M = np.cos(math.pi / N * (n + 0.5) * k)
    scale = np.ones(K, dtype=np.float64)
    scale[0] = 1.0 / math.sqrt(N)
    scale[1:] = math.sqrt(2.0 / N)
    return (M * scale[:, None]).astype(np.float32)


def dequantize(bytes_arr):
    """Convert uint8 bytes to float: (byte/255)*8 - 4."""
    return (bytes_arr.astype(np.float32) / 255.0) * 8.0 - 4.0


def train_linear(Z, y, C, rng, l2, epochs):
    """Train logistic regression with Adam on features Z (n, K). Returns W (K, C), b (C)."""
    n, K = Z.shape
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            grads = [z.T @ g + l2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return params[0], params[1]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X_bytes.shape[0]
    # Dequantize
    X_float = dequantize(X_bytes)
    # Split 80/20 for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, val_idx = idx[:split], idx[split:]
    X_train, y_train = X_float[train_idx], y[train_idx]
    X_val, y_val = X_float[val_idx], y[val_idx]
    # Grid search
    best_acc, best_K, best_l2 = -1, K_CHOICES[0], L2_CHOICES[0]
    rng = np.random.default_rng(SEED)
    for K in K_CHOICES:
        DCT = dct_matrix(d, K)
        Z_train = X_train @ DCT.T
        Z_val = X_val @ DCT.T
        for l2 in L2_CHOICES:
            rng_train = np.random.default_rng(SEED)
            W, b = train_linear(Z_train, y_train, C, rng_train, l2, min(MAX_EPOCHS, math.ceil(SAMPLES / len(train_idx))))
            # Evaluate
            scores = Z_val @ W + b
            pred = scores.argmax(axis=1)
            acc = (pred == y_val).mean()
            if acc > best_acc:
                best_acc, best_K, best_l2 = acc, K, l2
    # Retrain on all data with best hyperparameters
    DCT = dct_matrix(d, best_K)
    Z_all = X_float @ DCT.T
    rng_final = np.random.default_rng(SEED)
    W, b = train_linear(Z_all, y, C, rng_final, best_l2, min(MAX_EPOCHS, math.ceil(SAMPLES / n)))
    # Write weights.bin
    # Magic: 0x4443544C ('LTCD' little-endian)
    header = struct.pack("<4i", 0x4443544C, d, best_K, C)
    out = header + DCT.tobytes() + W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* DCT-linear inference: ./infer weights.bin in.rec N
 * Weights format: magic(0x4443544C), d, K, C; float32 DCT[K][d], W[K][C], b[C].
 * Input: 64-byte records (quantized). Output: one byte class per record. */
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
    if (nw < 16 || hd[0] != 0x4443544C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C < 1 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4L * ((long)K * d + (long)K * C + C);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *DCT = (const float *)(hd + 4);
    const float *W = DCT + (long)K * d;
    const float *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *coeff = malloc(sizeof(float) * K);
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Dequantize and compute DCT coefficients
        for (int j = 0; j < K; j++) coeff[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            float val = (xi[j] / 255.0f) * 8.0f - 4.0f;
            for (int r = 0; r < K; r++) coeff[r] += val * DCT[(long)r * d + j];
        }
        // Linear classification
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int r = 0; r < K; r++) {
            float cr = coeff[r];
            for (int c = 0; c < C; c++) score[c] += cr * W[(long)r * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```