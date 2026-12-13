```hypothesis
Family: label-fm (Factorization Machine). Adult has mixed categorical/ordinal features where pairwise interactions (e.g., education×occupation) are predictive. FM captures these with low-rank latent vectors (k=8), adding only O(d·k) compute per item. Beats label-linear (0.8524) if interactions matter; fails if dev accuracy ≤0.8524 or inference cost exceeds label-linear.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only. FM with bias, linear weights, and k=8 latent vectors.
Logistic loss, Adam lr=1e-2, L2=1e-4, batch=256, epochs=20. Exports: magic 0x464D4C31, d, k, C, w0, w_lin[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 1e-2
L2 = 1e-4
BATCH = 256
EPOCHS = 20
K = 8          # latent dimension
MAGIC = 0x464D4C31  # "FML1"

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
    assert C == 2, "only binary supported"
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0/1
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # parameters (float32)
    w0 = np.float32(0.0)
    w_lin = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K)) * np.sqrt(2.0 / K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_lin = np.zeros_like(w_lin)
    v_lin = np.zeros_like(w_lin)
    m_V = np.zeros_like(V)
    v_V = np.zeros_like(V)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # forward
            linear = np.zeros(B, dtype=np.float32)
            sum_V = np.zeros((B, K), dtype=np.float32)
            sum_V_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = Xb[:, j]
                linear += w_lin[j, v]
                Vj = V[j, v]                 # (B, K)
                sum_V += Vj
                sum_V_sq += Vj * Vj

            inter = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)
            logit = w0 + linear + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)   # (B,)

            # gradients
            g_w0 = np.mean(grad)
            g_lin = np.zeros_like(w_lin)
            g_V = np.zeros_like(V)

            for j in range(d):
                v = Xb[:, j]
                np.add.at(g_lin[j], v, grad)
                # delta = grad[:,None] * (sum_V - V[j, v])
                delta = grad[:, None] * (sum_V - V[j, v])
                np.add.at(g_V[j], v, delta)

            # L2
            g_w0 += L2 * w0
            g_lin += L2 * w_lin
            g_V += L2 * V

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_hat = m_w0 / (1 - beta1 ** t)
            v_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_hat / (np.sqrt(v_hat) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            w_lin -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            V -= LR * (m_V / (1 - beta1 ** t)) / (np.sqrt(v_V / (1 - beta2 ** t)) + eps)

    # write weights
    # layout: magic, d, K, C, w0, w_lin[d*256], V[d*256*K] (all float32 little-endian)
    header = struct.pack("<4i", MAGIC, d, K, C)
    body = struct.pack("<f", w0)
    body += w_lin.astype("<f4").tobytes()
    body += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected model dims\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *w_lin = p + 1;
    const float *V = w_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_V[8], sum_V_sq[8];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int f = 0; f < K; f++) { sum_V[f] = 0.0f; sum_V_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += w_lin[(long)j * 256 + v];
            const float *Vjv = V + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = Vjv[f];
                sum_V[f] += val;
                sum_V_sq[f] += val * val;
            }
        }
        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += sum_V[f] * sum_V[f] - sum_V_sq[f];
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```