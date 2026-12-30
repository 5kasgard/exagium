```hypothesis
Family: label-dct (logistic regression on first 16 DCT-II coefficients). 
Why: Anomalies are spikes, level shifts, and frequency changes in a sinusoidal signal; DCT concentrates signal energy and frequency changes into few low-frequency coefficients, making anomalies more linearly separable than raw time-domain bytes. 
Failure signal: If dev accuracy does not exceed label-linear (or matches it with higher per-item CPU cost), the DCT features do not capture the anomaly types better than the linear model on raw bytes.
```
```python
"""label-dct: logistic regression on first 16 DCT-II coefficients of 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x44435401 ('DCT\x01'), K=16, mean[K], std[K], W[K][2], b[2] (all float32)."""
import json, math, struct, sys

import numpy as np

K = 16          # number of DCT coefficients to keep
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def dct2(x, K):
    """Type-II DCT for length 64, return first K coefficients. x: (64,) float32."""
    N = 64
    n = np.arange(N, dtype=np.float32)
    k = np.arange(K, dtype=np.float32)[:, None]  # (K,1)
    # DCT-II: sum_{n=0}^{N-1} x[n] * cos(pi * k * (n + 0.5) / N)
    cos = np.cos(np.pi * k * (n + 0.5) / N).astype(np.float32)  # (K, N)
    return cos @ x  # (K,)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    assert C == 2

    # Compute DCT features
    N = X_bytes.shape[0]
    X_dct = np.zeros((N, K), dtype=np.float32)
    for i in range(N):
        # Convert bytes to float in [-1, 1] range (original signal was (x+4)/8*255 clipped)
        # We'll use the raw bytes as float; linear shift/scale doesn't affect normalized DCT.
        x = X_bytes[i].astype(np.float32)
        X_dct[i] = dct2(x, K)

    # Normalize per coefficient
    mean = X_dct.mean(axis=0)
    std = X_dct.std(axis=0)
    std[std == 0] = 1.0
    Z = (X_dct - mean) / std

    n, k = Z.shape
    assert k == K

    rng = np.random.default_rng(SEED)
    # Logistic regression weights
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            scores = z @ W + b
            g = softmax_grad(scores, yy)
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights: magic, K, mean[K], std[K], W[K][C], b[C]
    magic = 0x44435401
    out = struct.pack("<2i", magic, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-dct inference: ./infer weights.bin in.rec N
 * Input: 64-byte records. Output: one-byte class per record.
 * Weights format: magic 0x44435401, int32 K, float32 mean[K], std[K], W[K][2], b[2]. */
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

/* Precomputed cosine matrix for DCT-II, K=16, N=64: cos(pi * k * (n + 0.5) / 64) */
static const float dct_cos[16][64] = {
#include "dct_cos.h"
};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hdr = (int32_t *)wb;
    if (hdr[0] != 0x44435401) { fprintf(stderr, "bad magic\n"); return 3; }
    int K = hdr[1];
    if (K != 16) { fprintf(stderr, "unexpected K=%d\n", K); return 3; }
    long expected = 8 + (long)K * 4 * 4; /* mean, std, W[K][2], b[2] */
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hdr + 2);
    const float *std  = mean + K;
    const float *W    = std + K;       /* [K][2] */
    const float *b    = W + K * 2;     /* [2] */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[16];
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }

        /* Compute first 16 DCT-II coefficients */
        for (int c = 0; c < K; c++) {
            float sum = 0.0f;
            const float *cos_row = dct_cos[c];
            for (int n = 0; n < 64; n++) {
                sum += xi[n] * cos_row[n];
            }
            feat[c] = (sum - mean[c]) / std[c];
        }

        /* Logistic regression */
        scores[0] = b[0]; scores[1] = b[1];
        for (int c = 0; c < K; c++) {
            scores[0] += feat[c] * W[c * 2 + 0];
            scores[1] += feat[c] * W[c * 2 + 1];
        }

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```