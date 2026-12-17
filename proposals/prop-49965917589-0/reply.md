```hypothesis
Family: label-pca-linear. Anomalies are deviations from a low-dimensional sinusoidal manifold. PCA on normal (class 0) windows captures this manifold; reconstruction error + top-K scores form a low-dimensional feature space where anomalies separate linearly. A linear classifier on K=8 scores + 1 reconstruction error (9 features) should beat raw-byte logistic regression (64 features) by focusing on the normal subspace. If dev accuracy does not exceed label-linear, the manifold assumption is wrong or K is too small.
```
```python
"""label-pca-linear: PCA on normal windows + linear classifier on scores + recon error.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy + stdlib only."""
import json, math, struct, sys

import numpy as np

K = 8                 # number of principal components
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x50434131    # "PCA1"

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    assert d == 64 and C == 2

    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float32)

    # PCA on class 0 only
    X0 = Xf[y == 0]
    mu = X0.mean(axis=0, dtype=np.float32)
    X0c = X0 - mu
    # SVD: X0c = U S Vh, components = Vh[:K]
    _, _, Vh = np.linalg.svd(X0c, full_matrices=False)
    comp = Vh[:K].astype(np.float32)           # (K, d)

    # Project all data
    Xc = Xf - mu
    scores = Xc @ comp.T                        # (n, K)
    norm2 = np.sum(Xc * Xc, axis=1, dtype=np.float32)
    score2 = np.sum(scores * scores, axis=1, dtype=np.float32)
    recon_err = (norm2 - score2).astype(np.float32)   # (n,)
    Z = np.column_stack([scores, recon_err]).astype(np.float32)  # (n, K+1)

    # Logistic regression on Z (same Adam as label-linear)
    k = Z.shape[1]
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    params = [W, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    def sg(logits, yy):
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
            g = sg(logits, yy)
            grads = [z.T @ g + L2 * W, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export weights
    # magic, d, K, C; mu[d]; comp[K][d]; W[k][C]; b[C]  all float32 little-endian
    k = K + 1
    expected = 16 + 4 * (d + K * d + k * C + C)
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += comp.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    assert len(out) == expected
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-pca-linear inference: ./infer weights.bin in.rec N
 * Input record: 64 bytes. Output: 1 byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x50434131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 64 || K <= 0 || K > 32) { fprintf(stderr, "bad header\n"); return 3; }
    int k = K + 1;
    long expected = 16L + 4L * (d + K * d + k * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *comp = mu + d;                       // K x d
    const float *W = comp + (long)K * d;              // k x C
    const float *b = W + (long)k * C;                 // C

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xc = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        // Center and compute norm2
        float norm2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j] - mu[j];
            xc[j] = v;
            norm2 += v * v;
        }
        // Scores = xc @ comp^T
        float score2 = 0.0f;
        for (int u = 0; u < K; u++) {
            float sum = 0.0f;
            const float *cu = comp + (long)u * d;
            for (int j = 0; j < d; j++) sum += xc[j] * cu[j];
            scores[u] = sum;
            score2 += sum * sum;
        }
        float recon_err = norm2 - score2;

        // Linear classifier on [scores, recon_err]
        for (int c = 0; c < C; c++) logits[c] = b[c];
        for (int u = 0; u < K; u++) {
            float su = scores[u];
            for (int c = 0; c < C; c++) logits[c] += su * W[(long)u * C + c];
        }
        for (int c = 0; c < C; c++) logits[c] += recon_err * W[(long)K * C + c];

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```