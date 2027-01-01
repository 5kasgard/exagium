```hypothesis
Family: haarfeat (Haar wavelet features + linear classifier). The 64-sample windows are quantized noisy sinusoids; anomalies are localized (spike, level shift, frequency change). Haar wavelet transform decorrelates the signal and concentrates anomalies in detail coefficients. Taking absolute values of detail coefficients (63 of them) plus the final approximation (1) gives 64 features that are sensitive to both positive and negative deviations. A linear classifier on these fixed non-linear features should capture anomalies better than raw-byte linear model, with similar inference cost (O(64) Haar + 64x2 dot product).
``` 
```python
"""Haar wavelet feature family for anomaly detection.
train.py: reads card, train.in, train.key; writes weights.bin.
Features: per-position z-score -> Haar transform -> absolute value on all detail coefficients -> logistic regression (2 classes).
Weights format: magic 0x48414152 ('HAAR'), d=64, num_features=64, C=2; then mean[64], std[64], W2[64*2], b2[2] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
INV_SQRT2 = 1.0 / math.sqrt(2.0)

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def haar_transform(x):
    """In-place Haar wavelet transform on last dimension (length 64). Returns transformed array."""
    n = 64
    a = x.copy()
    while n > 1:
        half = n // 2
        even = a[..., 0:n:2]
        odd = a[..., 1:n:2]
        a[..., :half] = (even + odd) * INV_SQRT2
        a[..., half:n] = (even - odd) * INV_SQRT2
        n = half
    return a

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n, d = X_bytes.shape
    assert d == 64

    # Z-score per position using training statistics
    mu = X_bytes.mean(axis=0).astype(np.float64)
    sd = X_bytes.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    X_z = (X_bytes.astype(np.float64) - mu) / sd

    # Haar transform + absolute value on details (indices 1..63)
    X_haar = haar_transform(X_z)
    X_haar[:, 1:] = np.abs(X_haar[:, 1:])
    Z = X_haar.astype(np.float32)  # (n, 64)

    # Logistic regression with Adam (same as label-linear but on 64 features)
    rng = np.random.default_rng(SEED)
    k = Z.shape[1]
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(logits, yy):
        logits = logits - logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            logits = z @ W + b
            g = softmax_grad(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights.bin
    # magic, d, num_features, C
    header = struct.pack("<4i", 0x48414152, d, 64, C)
    # mean[64], std[64] as float32
    mean_bytes = mu.astype("<f4").tobytes()
    std_bytes = sd.astype("<f4").tobytes()
    # W2[64*2], b2[2]
    W2_bytes = W.astype("<f4").tobytes()
    b2_bytes = b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + mean_bytes + std_bytes + W2_bytes + b2_bytes)

if __name__ == "__main__":
    main()
```
```c
/* Haar wavelet feature inference: ./infer weights.bin in.rec N
 * Weights format (little-endian):
 *   int32 magic=0x48414152, d=64, num_features=64, C=2
 *   float32 mean[64], std[64], W2[64*2] (row-major: feature x class), b2[2]
 * Input record: 64 bytes. Output record: 1 byte (class 0 or 1). */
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
    if (nw < 16 || hd[0] != 0x48414152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], num_feat = hd[2], C = hd[3];
    if (d != 64 || num_feat != 64 || C != 2) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 64L*4 + 64L*4 + 64L*2*4 + 2L*4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + 64;
    const float *W2   = std + 64;
    const float *b2   = W2 + 64*2;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], a[64], score[2];
    const float INV_SQRT2 = 0.7071067811865475f;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        // Z-score
        for (int j = 0; j < 64; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // In-place Haar transform (length 64)
        memcpy(a, z, sizeof(float)*64);
        int n = 64;
        while (n > 1) {
            int half = n / 2;
            for (int j = 0; j < half; j++) {
                float even = a[2*j];
                float odd  = a[2*j + 1];
                a[j] = (even + odd) * INV_SQRT2;
                a[half + j] = (even - odd) * INV_SQRT2;
            }
            n = half;
        }
        // Absolute value on detail coefficients (indices 1..63)
        for (int j = 1; j < 64; j++) a[j] = fabsf(a[j]);

        // Linear classifier: score = a @ W2 + b2
        score[0] = b2[0]; score[1] = b2[1];
        for (int j = 0; j < 64; j++) {
            float aj = a[j];
            score[0] += aj * W2[j*2 + 0];
            score[1] += aj * W2[j*2 + 1];
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```