```hypothesis
Family: label-fm (factorization machine with per-class latent vectors, K=4).
Why: Captures pairwise feature interactions via low-rank dot products, which are crucial for tabular data with mixed ordinal/categorical columns, while adding only ~112 KB weights and ~200 multiply-adds per record. Beats label-linear (0.8524) if interactions matter; fails to beat it if linear effects dominate or K=4 is too small.
```python
"""Factorization machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Model: logit_c = bias_c + sum_f w_c[f][x_f] + 0.5*(||sum_f v_c[f][x_f]||^2 - sum_f ||v_c[f][x_f]||^2)
Exported as: magic(0x464D3132), d, C, K; float32 bias[C], w[C][d][256], v[C][d][256][K] (all little-endian)."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, MAX_EPOCHS = 1, 0.01, 1e-5, 64, 50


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
    n, d = X.shape
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # parameters
    bias = np.zeros(C, np.float32)
    w = np.zeros((C, d, 256), np.float32)
    v = (rng.normal(0, 0.01, (C, d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    for epoch in range(MAX_EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # forward
            linear = bias[:, None] + np.sum(w[:, np.arange(d), xb.T], axis=1)  # (C, B)
            L = np.zeros((C, B, K), np.float32)
            sum_v_sq = np.zeros((C, B), np.float32)
            for f in range(d):
                v_g = v[:, f, xb[:, f], :]      # (C, B, K)
                L += v_g
                sum_v_sq += np.sum(v_g * v_g, axis=2)
            norm_L_sq = np.sum(L * L, axis=2)
            inter = 0.5 * (norm_L_sq - sum_v_sq)  # (C, B)
            logits = linear + inter                # (C, B)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=0, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=0, keepdims=True)
            dlogits = probs.copy()
            dlogits[yb, np.arange(B)] -= 1.0       # (C, B)

            # gradients
            dbias = dlogits.sum(axis=1)            # (C,)
            dw = np.zeros_like(w)
            dv = np.zeros_like(v)

            # accumulate dw per feature
            for f in range(d):
                vals = xb[:, f]
                for c in range(C):
                    np.add.at(dw[c, f], vals, dlogits[c])

            # accumulate dv
            for f in range(d):
                vals = xb[:, f]
                v_g = v[:, f, vals, :]             # (C, B, K)
                # dinter/dv = dlogits * (L - v_g)   broadcast over K
                grad_v = dlogits[:, :, None] * (L - v_g)   # (C, B, K)
                for c in range(C):
                    np.add.at(dv[c, f, vals], np.arange(B)[:, None], grad_v[c])

            # L2 regularization on w and v (not bias)
            dw += L2 * w
            dv += L2 * v

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * dbias * dbias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * dw
            v_w = beta2 * v_w + (1 - beta2) * dw * dw
            m_hat = m_w / (1 - beta1 ** t)
            v_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # v
            m_v = beta1 * m_v + (1 - beta1) * dv
            v_v = beta2 * v_v + (1 - beta2) * dv * dv
            m_hat = m_v / (1 - beta1 ** t)
            v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D3132  # "FM12"
    header = struct.pack("<4i", magic, d, C, K)
    out = header
    out += bias.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Format: int32 magic(0x464D3132), d, C, K; float32 bias[C], w[C][d][256], v[C][d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 64) { fprintf(stderr, "bad C/K\n"); return 3; }
    size_t expected = 16
        + (size_t)C * sizeof(float)
        + (size_t)C * d * 256 * sizeof(float)
        + (size_t)C * d * 256 * K * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *w = bias + C;
    const float *v = w + (size_t)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *L = (float *)malloc((size_t)C * K * sizeof(float));
    float *logits = (float *)malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            logits[c] = bias[c];
            for (int kk = 0; kk < K; kk++) L[c * K + kk] = 0.0f;
        }

        for (int f = 0; f < d; f++) {
            unsigned char val = xi[f];
            for (int c = 0; c < C; c++) {
                logits[c] += w[((size_t)c * d + f) * 256 + val];
                const float *v_ptr = &v[((size_t)c * d + f) * 256 * K + (size_t)val * K];
                for (int kk = 0; kk < K; kk++) L[c * K + kk] += v_ptr[kk];
            }
        }

        unsigned char best = 0;
        float best_logit = -INFINITY;
        for (int c = 0; c < C; c++) {
            float norm_L_sq = 0.0f, sum_v_sq = 0.0f;
            for (int kk = 0; kk < K; kk++) norm_L_sq += L[c * K + kk] * L[c * K + kk];
            for (int f = 0; f < d; f++) {
                unsigned char val = xi[f];
                const float *v_ptr = &v[((size_t)c * d + f) * 256 * K + (size_t)val * K];
                for (int kk = 0; kk < K; kk++) sum_v_sq += v_ptr[kk] * v_ptr[kk];
            }
            float inter = 0.5f * (norm_L_sq - sum_v_sq);
            float logit = logits[c] + inter;
            if (logit > best_logit) { best_logit = logit; best = (unsigned char)c; }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```