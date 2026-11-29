```hypothesis
We propose a factorized quadratic model (label-quadratic) that adds a low-rank quadratic term to a linear model.
The quadratic term captures pairwise feature interactions (e.g., pixel co-occurrences in digits) via a shared
latent space of size k=16, keeping parameters and inference cost low (O(d*k + C*k) per item).
This should beat label-linear on optdigits because digit shapes benefit from stroke interactions.
If dev accuracy does not exceed 0.9613 (label-linear), the quadratic terms add no useful signal.
```
```python
"""Factorized quadratic model for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes ordinal bytes as z-scores.
Model: score_c = b_c + x^T W_c + sum_{l=1}^k A_{c,l} (x^T V_l)^2
where V is d x k, W is C x d, A is C x k. Trained with Adam.
Exports: magic 0x51554144, d, k, C; float32 mu[d], sigma[d], V[d][k], W[C][d], A[C][k], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR, L2, BATCH, EPOCHS = 1e-2, 1e-4, 64, 100
K = 16  # latent dimension for quadratic term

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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # encode ordinal features as z-scores
    mu = X.mean(axis=0).astype(np.float32)
    sigma = X.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X_enc = ((X - mu) / sigma).astype(np.float32)  # (n, d)

    # initialize parameters
    V = (rng.uniform(-1, 1, (d, K)) * math.sqrt(6.0 / d)).astype(np.float32)
    W = (rng.uniform(-1, 1, (C, d)) * math.sqrt(6.0 / d)).astype(np.float32)
    A = (rng.uniform(-1, 1, (C, K)) * math.sqrt(6.0 / K)).astype(np.float32)
    b = np.zeros(C, np.float32)

    params = [V, W, A, b]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    n = X_enc.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = X_enc[idx]          # (B, d)
            yy = y[idx]             # (B,)

            # forward
            z = x @ V               # (B, K)
            z2 = z * z              # (B, K)
            scores = x @ W.T + z2 @ A.T + b  # (B, C)

            # softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(len(yy)), yy] -= 1.0
            probs /= len(yy)        # (B, C) gradient wrt scores

            # gradients
            gW = probs.T @ x + L2 * W                  # (C, d)
            gb = probs.sum(axis=0)                     # (C,)
            gA = probs.T @ z2 + L2 * A                 # (C, K)
            # gradient wrt z: probs @ A * 2z  (B, K)
            gz = (probs @ A) * (2.0 * z)               # (B, K)
            gV = x.T @ gz + L2 * V                     # (d, K)

            grads = [gV, gW, gA, gb]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # pack weights
    # magic, d, K, C
    out = struct.pack("<4i", 0x51554144, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sigma.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += A.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Factorized quadratic model inference: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal). Output: one byte class index.
 * Weights format: magic 0x51554144, int32 d, K, C; float32 mu[d], sigma[d], V[d][K], W[C][d], A[C][K], b[C]. */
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
    if (nw < 16 || hd[0] != 0x51554144) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }

    size_t expected = 16
        + (size_t)d * 4 * 2          // mu, sigma
        + (size_t)d * K * 4          // V
        + (size_t)C * d * 4          // W
        + (size_t)C * K * 4          // A
        + (size_t)C * 4;             // b
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expected %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *mu = p; p += d;
    const float *sigma = p; p += d;
    const float *V = p; p += (size_t)d * K;
    const float *W = p; p += (size_t)C * d;
    const float *A = p; p += (size_t)C * K;
    const float *b = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *enc = malloc(sizeof(float) * d);
    float *z = malloc(sizeof(float) * K);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // encode
        for (int j = 0; j < d; j++) enc[j] = (xi[j] - mu[j]) / sigma[j];

        // z = enc^T V
        for (int l = 0; l < K; l++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++) sum += enc[j] * V[(size_t)j * K + l];
            z[l] = sum;
        }

        // scores = b + enc^T W^T + (z^2)^T A^T
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float ej = enc[j];
            for (int c = 0; c < C; c++) scores[c] += ej * W[(size_t)c * d + j];
        }
        for (int l = 0; l < K; l++) {
            float zl2 = z[l] * z[l];
            for (int c = 0; c < C; c++) scores[c] += zl2 * A[(size_t)c * K + l];
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```