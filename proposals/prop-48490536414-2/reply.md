```hypothesis
We propose a factorization machine (FM) with per-byte embeddings (K=8) to capture pairwise feature interactions. The Adult dataset has known interactions (e.g., education×occupation, marital×sex) that linear models miss. FM adds only O(d·K) parameters (≈32k floats) and inference cost O(d·K) ≈ 112 multiply-adds per item, far cheaper than GBDT. Training uses Adam on the full training set with deterministic seed. If it fails to beat label-linear (0.8524), the interactions are either not predictive or the model overfits the small data.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Encoding: each of the 14 bytes is a categorical feature with 256 values.
Model: logit = bias + Σ_j w[j,x_j] + ½ Σ_k ( (Σ_j e[j,x_j,k])² - Σ_j e[j,x_j,k]² )
Weights file: magic=0x464D4C31, int32 d, K, C; float32 bias; float32 w[d][256]; float32 e[d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 8
LR = 1e-2
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100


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
    assert C == 2, "binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.float32(0.0)
    w = (rng.normal(0, 0.01, (d, 256))).astype(np.float32)
    e = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_e, v_e = np.zeros_like(e), np.zeros_like(e)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d) uint8
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # forward
            linear = bias + np.sum(w[np.arange(d), xb.T], axis=0)   # (B,)
            sum_e = np.zeros((B, K), np.float32)
            sum_e_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                ej = e[j, xb[:, j], :]          # (B, K)
                sum_e += ej
                sum_e_sq += ej * ej
            interaction = 0.5 * np.sum(sum_e * sum_e - sum_e_sq, axis=1)
            logit = linear + interaction

            # loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))      # sigmoid
            grad_logit = (p - yb).astype(np.float32)    # (B,)

            # gradients
            g_bias = np.sum(grad_logit)
            g_w = np.zeros_like(w)
            g_e = np.zeros_like(e)
            for j in range(d):
                xj = xb[:, j]
                # linear weight gradient
                np.add.at(g_w[j], xj, grad_logit)
                # embedding gradient
                ej = e[j, xj, :]                  # (B, K)
                # d/d e_jk = grad_logit * (sum_e_k - e_jk)
                grad_e = grad_logit[:, None] * (sum_e - ej)   # (B, K)
                np.add.at(g_e[j], xj, grad_e)

            # L2 regularization
            g_w += L2 * w
            g_e += L2 * e

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)
            # e
            m_e = beta1 * m_e + (1 - beta1) * g_e
            v_e = beta2 * v_e + (1 - beta2) * g_e * g_e
            m_hat_e = m_e / (1 - beta1 ** t)
            v_hat_e = v_e / (1 - beta2 ** t)
            e -= LR * m_hat_e / (np.sqrt(v_hat_e) + eps)

    # write weights
    magic = 0x464D4C31  # 'FML1'
    expected = 16 + 4 * (1 + d * 256 + d * 256 * K)
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    assert len(out) == expected, f"size mismatch {len(out)} vs {expected}"
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output: one byte class index (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0 || d > 256 || K > 256) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16L + 4L * (1L + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *e = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        // linear part
        for (int j = 0; j < d; j++) logit += w[(long)j * 256 + xi[j]];

        // FM interaction
        for (int kk = 0; kk < K; kk++) {
            float sum_e = 0.0f, sum_e_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = e[((long)j * 256 + xi[j]) * K + kk];
                sum_e += v;
                sum_e_sq += v * v;
            }
            logit += 0.5f * (sum_e * sum_e - sum_e_sq);
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```