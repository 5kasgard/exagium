```hypothesis
Family: label-fm (Factorization Machine with small embeddings). 
Adult income has strong pairwise feature interactions (e.g., education × occupation, marital-status × relationship) that linear models miss. A factorization machine learns a latent vector per feature value, capturing all pairwise interactions via dot products. With embedding dim k=8, the model adds only ~32 KiB and ~2k FLOPs/item, staying near label-linear's speed while boosting accuracy. If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 1000 Ir/item, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D0001, d, k, C=1; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Global index for (feature, value): idx = f*256 + v
    idx = X + (np.arange(d, dtype=np.uint16) * 256)  # (n, d)

    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros(d * 256, dtype=np.float32)
    emb = (rng.normal(0, 1/math.sqrt(K), (d * 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = idx[order[s:s+BATCH]]
            batch_y = y[order[s:s+BATCH]]
            bsz = len(batch_y)

            # Gather parameters
            lin_w = linear[batch_idx]                 # (bsz, d)
            emb_w = emb[batch_idx]                    # (bsz, d, K)

            # Forward
            sum_emb = emb_w.sum(axis=1)               # (bsz, K)
            sum_sq_emb = (emb_w**2).sum(axis=1)       # (bsz, K)
            interaction = 0.5 * np.sum(sum_emb**2 - sum_sq_emb, axis=1)  # (bsz,)
            linear_sum = lin_w.sum(axis=1)            # (bsz,)
            logit = bias + linear_sum + interaction   # (bsz,)

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - batch_y).astype(np.float32) / bsz  # (bsz,)

            # Gradients
            g_bias = grad.sum()
            g_lin = np.zeros_like(linear)
            np.add.at(g_lin, batch_idx.ravel(), np.repeat(grad, d))
            # grad_emb: (bsz, d, K) = grad[:,None,None] * (sum_emb[:,None,:] - emb_w)
            g_emb = grad[:, None, None] * (sum_emb[:, None, :] - emb_w)  # (bsz, d, K)
            g_emb = g_emb.reshape(-1, K)
            g_emb_idx = batch_idx.ravel()
            g_emb_acc = np.zeros_like(emb)
            np.add.at(g_emb_acc, g_emb_idx, g_emb)

            # L2 regularization
            g_lin += L2 * linear
            g_emb_acc += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9**t)) / (np.sqrt(v_bias / (1 - 0.999**t)) + 1e-8)
            # linear
            m_lin = 0.9 * m_lin + 0.1 * g_lin
            v_lin = 0.999 * v_lin + 0.001 * g_lin * g_lin
            linear -= LR * (m_lin / (1 - 0.9**t)) / (np.sqrt(v_lin / (1 - 0.999**t)) + 1e-8)
            # emb
            m_emb = 0.9 * m_emb + 0.1 * g_emb_acc
            v_emb = 0.999 * v_emb + 0.001 * g_emb_acc * g_emb_acc
            emb -= LR * (m_emb / (1 - 0.9**t)) / (np.sqrt(v_emb / (1 - 0.999**t)) + 1e-8)

    # Write weights
    out = struct.pack("<4i", 0x464D0001, d, K, 1)
    out += struct.pack("<f", bias)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || d < 1 || K < 1 || d > 256) { fprintf(stderr, "bad header\n"); return 3; }
    size_t expected = 16 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (size_t)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias;
        memset(sum_emb, 0, K * sizeof(float));

        for (int f = 0; f < d; f++) {
            uint32_t idx = f * 256 + xi[f];
            logit += linear[idx];
            const float *e = emb + (size_t)idx * K;
            for (int kk = 0; kk < K; kk++) sum_emb[kk] += e[kk];
        }

        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sum_emb[kk];
            inter += s * s;
        }
        for (int f = 0; f < d; f++) {
            uint32_t idx = f * 256 + xi[f];
            const float *e = emb + (size_t)idx * K;
            for (int kk = 0; kk < K; kk++) inter -= e[kk] * e[kk];
        }
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```