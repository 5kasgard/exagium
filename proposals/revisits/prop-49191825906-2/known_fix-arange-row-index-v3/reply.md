```hypothesis
We propose a Factorization Machine (FM) with latent dimension k=4. FMs capture pairwise feature interactions via low-rank embeddings, which suits tabular data with mixed categorical/ordinal columns. The model remains lightweight: ~14k parameters, inference is a few vector ops per feature. If dev accuracy does not exceed label-linear's 0.8524 or inference cost exceeds ~719 Ir/item, the hypothesis fails.
```
```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Encodes each feature value (0-255) with a scalar weight and a k-dim vector.
Logistic loss, Adam optimizer, L2 regularization. Exports: magic, d, k, C, w0, w[d*256], V[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 256, 15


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
    d = X.shape[1]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: w0 (scalar), w[d,256], V[d,256,K]
    w0 = np.float32(0.0)
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X.shape[0]
    y_bin = (y * 2 - 1).astype(np.float32)  # -1, 1

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y_bin[idx]      # (B,)

            # Forward
            w_x = w0 + np.sum(w[np.arange(d), xb.T], axis=0)  # (B,)
            V_x = np.sum(V[np.arange(d), xb.T], axis=0)       # (B, K)
            V_x_sq = np.sum(V[np.arange(d), xb.T] ** 2, axis=0)  # (B, K)
            inter = 0.5 * np.sum(V_x ** 2 - V_x_sq, axis=1)   # (B,)
            logit = w_x + inter                               # (B,)

            # Logistic loss gradient
            z = -yb * logit
            p = 1.0 / (1.0 + np.exp(-z))  # sigmoid(-yb*logit) = 1/(1+exp(yb*logit))
            grad_logit = -yb * p          # (B,)

            # Gradients
            gw0 = grad_logit.mean() + L2 * w0
            gw = np.zeros_like(w)
            gV = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                # w gradient
                np.add.at(gw[j], vals, grad_logit)
                gw[j] /= BATCH
                gw[j] += L2 * w[j]
                # V gradient
                # For each sample, grad_logit * (V_x - V[j,val])
                V_x_batch = V_x  # (B, K)
                V_j = V[j, vals]  # (B, K)
                gV_j = grad_logit[:, None] * (V_x_batch - V_j)  # (B, K)
                np.add.at(gV[j], vals, gV_j)
                gV[j] /= BATCH
                gV[j] += L2 * V[j]

            t += 1
            # Adam update
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            m_V = beta1 * m_V + (1 - beta1) * gV
            v_V = beta2 * v_V + (1 - beta2) * gV * gV

            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)

            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Pack weights: magic, d, K, C, w0, w (d*256), V (d*256*K)
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4i f", magic, d, K, C, w0)
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D3100) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    float *p = (float *)(hd + 4);
    float w0 = p[0];
    float *w = p + 1;
    float *V = w + (long)d * 256;
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *V_sum = malloc(sizeof(float) * K);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float logit = w0;
        for (int j = 0; j < K; j++) V_sum[j] = 0.0f;
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            logit += w[(long)j * 256 + v];
            float *Vjv = V + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) V_sum[u] += Vjv[u];
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) {
            float vv = V_sum[u];
            inter += vv * vv;
        }
        // subtract sum of squares
        for (int j = 0; j < d; j++) {
            int v = xi[j];
            float *Vjv = V + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) inter -= Vjv[u] * Vjv[u];
        }
        logit += 0.5f * inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```