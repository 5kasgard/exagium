```hypothesis
Family: label-dct (Discrete Cosine Transform + linear). Anomalies are spectral: spikes excite high frequencies, level shifts boost DC, frequency changes shift spectral peaks. DCT coefficients capture this in 16 features vs 64 raw bytes. Inference uses per-position/byte lookup tables (64*256*16 floats) + small linear layer, similar cost to label-linear. If dev accuracy does not exceed label-linear, the spectral premise fails for this quantization/noise.
```
```python
"""label-dct: DCT features + logistic regression for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
K = 16  # number of DCT coefficients (0..K-1)
MAGIC = 0x44435431  # 'DCT1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct_basis(n, k):
    """Orthonormal DCT-II basis: shape (K, n)."""
    B = np.zeros((k, n), dtype=np.float64)
    B[0, :] = 1.0 / math.sqrt(n)
    for kk in range(1, k):
        B[kk, :] = math.sqrt(2.0 / n) * np.cos(math.pi * kk * (np.arange(n) + 0.5) / n)
    return B

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    C = card["classes"]
    assert C == 2

    # Load data
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    N = X_bytes.shape[0]

    # Split for tuning (last 20%)
    split = int(0.8 * N)
    X_tr, X_tune = X_bytes[:split], X_bytes[split:]
    y_tr, y_tune = y[:split], y[split:]

    # Dequantize: x = (byte/255)*8 - 4
    def dequant(Xb):
        return (Xb.astype(np.float64) / 255.0) * 8.0 - 4.0

    X_tr_f = dequant(X_tr)
    X_tune_f = dequant(X_tune)

    # DCT basis
    B = dct_basis(d, K)  # (K, d)

    # Features: Z = X_f @ B.T  -> (N, K)
    Z_tr = X_tr_f @ B.T
    Z_tune = X_tune_f @ B.T

    # Train logistic regression with Adam (same as label-linear)
    rng = np.random.default_rng(SEED)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(Z, yy):
        S = Z - Z.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / len(Z_tr)))
    for _ in range(epochs):
        order = rng.permutation(len(Z_tr))
        for s in range(0, len(Z_tr), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_tr[idx].astype(np.float32), y_tr[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Evaluate on tuning split (optional, but we fix K=16)
    scores_tune = Z_tune.astype(np.float32) @ W + b
    pred_tune = scores_tune.argmax(axis=1)
    acc_tune = (pred_tune == y_tune).mean()
    print(f"Tune accuracy: {acc_tune:.4f}", file=sys.stderr)

    # Retrain on all data
    X_all_f = dequant(X_bytes)
    Z_all = X_all_f @ B.T
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(epochs):
        order = rng.permutation(len(Z_all))
        for s in range(0, len(Z_all), BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z_all[idx].astype(np.float32), y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad_W, grad_b])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Build lookup tables T[n][v][k] = B[k][n] * (v*8/255 - 4)
    # Stored as flat [d][256][K] in row-major: (n*256 + v)*K + k
    T = np.zeros((d, 256, K), dtype=np.float32)
    for n in range(d):
        for v in range(256):
            x_val = v * (8.0 / 255.0) - 4.0
            for k in range(K):
                T[n, v, k] = B[k, n] * x_val

    # Write weights.bin
    # Header: magic, d, K, C (4 int32)
    # Then T as float32 [d*256*K]
    # Then W as float32 [K*C]
    # Then b as float32 [C]
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += T.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1).
 * Weights format: magic(0x44435431), d, K, C; float32 T[d][256][K]; float32 W[K][C]; float32 b[C]. */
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
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 16 || C != 2) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * K + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *T = (const float *)(hd + 4);
    const float *W = T + (long)d * 256 * K;
    const float *b = W + (long)K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float features[16], scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int kk = 0; kk < K; kk++) features[kk] = 0.0f;
        for (int n = 0; n < d; n++) {
            unsigned char v = xi[n];
            const float *t = T + ((long)n * 256 + v) * K;
            for (int kk = 0; kk < K; kk++) features[kk] += t[kk];
        }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int kk = 0; kk < K; kk++) {
            float f = features[kk];
            for (int c = 0; c < C; c++) scores[c] += f * W[(long)kk * C + c];
        }
        unsigned char best = 0;
        if (scores[1] > scores[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```