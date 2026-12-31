```hypothesis
Family: label-dct (DCT features + linear classifier). Computes first 16 DCT coefficients of per-position z-scored window via lookup tables, then logistic regression. Should capture frequency-domain anomalies (spikes=high-freq, level shift=DC, freq change=mid-freq) better than per-byte linear. Fails if per-position z-scoring destroys phase coherence or if anomalies don't project well onto first 16 DCT bases.
```

```python
"""label-dct: DCT feature extractor + linear classifier for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin
Per-position z-score, then orthonormal DCT-II (first K=16 coeffs), then Adam logistic regression.
Exported: int32 magic 0x44435431, d, K, C; float32 T[d][256][K]; float32 W[K][C]; float32 b[C]."""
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


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-position z-score parameters
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0

    # Orthonormal DCT-II basis: K x d
    # basis[k, j] = sqrt(2/d) * cos(pi * k * (j + 0.5) / d) for k>0, sqrt(1/d) for k=0
    j = np.arange(d, dtype=np.float64) + 0.5
    k = np.arange(K, dtype=np.float64)[:, None]
    basis = np.cos(np.pi * k * j / d)
    basis[0] *= math.sqrt(1.0 / d)
    basis[1:] *= math.sqrt(2.0 / d)
    basis = basis.astype(np.float32)  # K x d

    # Precompute lookup tables T[j][v][k] = ((v - mu[j]) / sd[j]) * basis[k, j]
    # Shape: d x 256 x K
    v = np.arange(256, dtype=np.float32)
    T = np.empty((d, 256, K), dtype=np.float32)
    for j_idx in range(d):
        z = (v - mu[j_idx]) / sd[j_idx]  # 256
        T[j_idx] = z[:, None] * basis[:, j_idx][None, :]  # 256 x K

    # Compute features for all training data: Z[n, K] = sum_j T[j, X_ij, :]
    n = X.shape[0]
    Z = np.zeros((n, K), dtype=np.float32)
    for j_idx in range(d):
        Z += T[j_idx, X[:, j_idx]]

    # Logistic regression on Z with Adam
    W = (rng.uniform(-1, 1, (K, C)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            # Softmax gradient
            S = z @ W + b
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            # Gradients
            grad_W = z.T @ g + L2 * W
            grad_b = g.sum(axis=0)
            grads = [grad_W, grad_b]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x44435431  # "DCT1"
    out = struct.pack("<4i", magic, d, K, C)
    out += T.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dct infer: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (argmax).
 * Weights: magic 0x44435431, d, K, C; float32 T[d][256][K]; float32 W[K][C]; float32 b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L + 4L * d * 256 * K + 4L * K * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *W = T + (long)d * 256 * K;
    const float *b = W + (long)K * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *coeff = malloc(sizeof(float) * K);
    float *score = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int kk = 0; kk < K; kk++) coeff[kk] = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *tj = T + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) coeff[kk] += tj[kk];
        }
        for (int c = 0; c < C; c++) score[c] = b[c];
        for (int kk = 0; kk < K; kk++) {
            float ck = coeff[kk];
            for (int c = 0; c < C; c++) score[c] += ck * W[(long)kk * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (score[c] > score[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```