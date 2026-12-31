```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, capturing non-linearities that logistic regression misses on tabular data with mixed categorical/ordinal features. Adult has known feature correlations (e.g., education/occupation, marital-status/relationship) that FM should exploit. With d=14 features and embedding dim k=8, inference is O(d*k) ≈ 112 FLOPs/item, far cheaper than GBDT. If dev accuracy ≤ 0.8524 (label-linear), interactions aren't helping.
```
```python
"""Factorization Machine for tabular label tasks: linear + factorized pairwise interactions.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Exports: magic, d, k, C, w0, w[d][256], v[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 300000, 50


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

    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xi = X[idx]           # (B, d)
            yi = y[idx]           # (B,)
            B = xi.shape[0]

            # Linear term: w0 + sum_j w[j, xi_j]
            lin = w0 + np.sum(w[np.arange(d), xi.T], axis=0)  # (B,)

            # Interaction term: 0.5 * (sum_j v_j)^2 - 0.5 * sum_j v_j^2
            # v_j shape (B, K) for each j
            v_sum = np.zeros((B, K), dtype=np.float32)
            v_sq_sum = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vj = v[j, xi[:, j]]          # (B, K)
                v_sum += vj
                v_sq_sum += vj * vj
            inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)

            logits = lin + inter
            # Binary logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yi).astype(np.float32)  # (B,)

            # Gradients
            gw0 = grad.mean()
            gw = np.zeros_like(w)
            gv = np.zeros_like(v)

            # Linear weight gradients
            for j in range(d):
                np.add.at(gw[j], xi[:, j], grad) / B

            # Embedding gradients
            for j in range(d):
                vj = v[j, xi[:, j]]          # (B, K)
                v_sum_minus_vj = v_sum - vj  # (B, K)
                gvj = grad[:, None] * v_sum_minus_vj / B  # (B, K)
                np.add.at(gv[j], xi[:, j], gvj)

            # L2 regularization
            gw += L2 * w
            gv += L2 * v

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1**t)) / (np.sqrt(v_w0 / (1 - beta2**t)) + eps)

            m_w = beta1 * m_w + (1 - beta1) * gw
            v_w = beta2 * v_w + (1 - beta2) * gw * gw
            w -= LR * (m_w / (1 - beta1**t)) / (np.sqrt(v_w / (1 - beta2**t)) + eps)

            m_v = beta1 * m_v + (1 - beta1) * gv
            v_v = beta2 * v_v + (1 - beta2) * gv * gv
            v -= LR * (m_v / (1 - beta1**t)) / (np.sqrt(v_v / (1 - beta2**t)) + eps)

    # Pack weights: magic, d, K, C, w0, w[d*256], v[d*256*K]
    magic = 0x464D3100  # "FM1\0"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (0 or 1).
 * Weights: magic(0x464D3100), d, K, C, w0, w[d][256], v[d][256][K] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C != 2) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(wb + 16);
    float w0 = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *vsum = malloc(sizeof(float) * K);
    float *vsqsum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int j = 0; j < K; j++) vsum[j] = 0.0f, vsqsum[j] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char xj = xi[j];
            lin += w[(long)j * 256 + xj];
            const float *vj = v + ((long)j * 256 + xj) * K;
            for (int kk = 0; kk < K; kk++) {
                float val = vj[kk];
                vsum[kk] += val;
                vsqsum[kk] += val * val;
            }
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = vsum[kk];
            inter += 0.5f * (s * s - vsqsum[kk]);
        }

        float logit = lin + inter;
        float p1 = 1.0f / (1.0f + expf(-logit));
        unsigned char pred = (p1 > 0.5f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```