```hypothesis
Family: label-dct (DCT-projected linear). Normal windows are noisy sinusoids; anomalies (spike, level shift, frequency change) alter the spectral signature. A linear classifier on the first 16 DCT-II coefficients of per-position z-scored windows concentrates normal signal energy in few coefficients while making anomalies more separable. Adds only ~1K FLOPs (64x16 matvec) over raw linear. Failure: if anomalies don't affect low-frequency DCT bins or per-position z-scoring destroys phase information critical for frequency-change detection.
```
```python
"""label-dct: DCT-projected linear classifier for anomaly detection.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-position z-scoring -> DCT-II (first K=16 coeffs) -> linear (Adam, same schedule as label-linear).
Weights: magic, d, K, C; mean[d], std[d], DCT_basis[K][d], W[K][C], b[C] (all float32 LE)."""
import json, math, struct, sys

import numpy as np

K = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def dct_basis(K, d):
    """DCT-II basis matrix [K, d], orthonormal."""
    n = np.arange(d) + 0.5
    k = np.arange(K).reshape(-1, 1)
    basis = np.cos(math.pi * k * n / d)
    basis[0] *= 1.0 / math.sqrt(2.0)
    basis *= math.sqrt(2.0 / d)
    return basis.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    assert d == 64

    rng = np.random.default_rng(SEED)

    # Per-position z-scoring parameters
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0

    # Normalize training data
    Z = (X.astype(np.float32) - mu) / sd  # [n, d]

    # DCT projection
    basis = dct_basis(K, d)  # [K, d]
    D = Z @ basis.T  # [n, K]

    # Logistic regression on DCT features (Adam)
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def softmax_grad(S, yy):
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(len(yy)), yy] -= 1.0
        return (P / len(yy)).astype(np.float32)

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / len(X)))):
        order = rng.permutation(len(X))
        for s in range(0, len(X), BATCH):
            idx = order[s:s + BATCH]
            dct_batch, yy = D[idx], y[idx]
            scores = dct_batch @ W + b
            g = softmax_grad(scores, yy)
            grads = [dct_batch.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x44435431, d, K, C)  # 'DCT1'
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += basis.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-dct infer: ./infer weights.bin in.rec N
 * Input: 64-byte windows. Per-position z-score -> DCT (K=16) -> linear -> argmax.
 * Weights: magic(0x44435431), d, K, C; mean[d], std[d], basis[K][d], W[K][C], b[C] (float32 LE). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x44435431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 16 || C != 2) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * (d + d + (long)K * d + (long)K * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *basis = std + d;           // [K][d]
    const float *W = basis + (long)K * d;   // [K][C]
    const float *b = W + (long)K * C;       // [C]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64], coeff[16], score[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];

        // DCT: coeff = basis * z
        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            const float *row = basis + (long)u * d;
            for (int j = 0; j < d; j++) sum += row[j] * z[j];
            coeff[u] = sum;
        }

        // Linear classifier
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            for (int u = 0; u < K; u++) sum += coeff[u] * W[(long)u * C + c];
            score[c] = sum;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```