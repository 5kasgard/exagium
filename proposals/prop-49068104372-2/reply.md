```hypothesis
Factorization Machine (FM) with per-feature-value linear weights and low-rank embeddings for pairwise interactions.
Adult has mixed categorical/ordinal features; FM captures interactions efficiently with O(d·k) inference.
With k=8 it should exceed label-linear's 0.8524 dev accuracy while staying under ~2000 Ir/item.
If dev accuracy ≤ 0.855 or inference cost > 5000 Ir/item, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weights format: magic 0x464D0001, int32 d, k, C; float32 bias, linear[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
K = 8                # embedding dimension
LR = 0.01            # Adam learning rate
L2 = 1e-4            # L2 regularization
BATCH = 256          # minibatch size
EPOCHS = 20          # training epochs
SEED = 1
INIT_SCALE = 0.01    # initial weight scale
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    types = card["input"]["types"]
    C = card["classes"]
    assert C == 2, "FM binary only"

    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Identify ordinal features
    ordinal = [t == "ordinal" for t in types]

    # Initialize parameters
    bias = 0.0
    linear = np.zeros((d, 256), dtype=np.float32)
    flat_emb = np.zeros((d * 256, K), dtype=np.float32)

    # For ordinal features, initialize linear weights with normalized values
    for j in range(d):
        if ordinal[j]:
            vals = X[:, j].astype(np.float64)
            mu, sd = vals.mean(), vals.std() or 1.0
            linear[j, :] = ((np.arange(256) - mu) / sd * INIT_SCALE).astype(np.float32)
        else:
            linear[j, :] = rng.normal(0, INIT_SCALE, 256).astype(np.float32)
    flat_emb[:] = rng.normal(0, INIT_SCALE, (d * 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(flat_emb)
    v_emb = np.zeros_like(flat_emb)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for start in range(0, n, BATCH):
            idx = order[start:start + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = len(idx)

            # Forward
            # linear_sum = bias + sum_j linear[j, xb[:,j]]
            lin_sum = bias + np.sum(linear[np.arange(d), xb.T], axis=0)  # (b,)

            # embeddings
            flat_idx = xb + np.arange(d) * 256          # (b, d)
            emb_batch = flat_emb[flat_idx]              # (b, d, K)
            sum_vec = emb_batch.sum(axis=1)             # (b, K)
            sum_sq_norms = (emb_batch ** 2).sum(axis=(1, 2))  # (b,)
            interaction = 0.5 * ((sum_vec ** 2).sum(axis=1) - sum_sq_norms)  # (b,)

            logit = lin_sum + interaction               # (b,)
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = p - yb                         # (b,)

            # Gradients
            grad_bias = grad_logit.mean()

            grad_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(grad_linear[j], xb[:, j], grad_logit)
            grad_linear /= b

            grad_emb = np.zeros_like(flat_emb)
            for j in range(d):
                vals = xb[:, j]
                emb_j = emb_batch[:, j, :]              # (b, K)
                diff = sum_vec - emb_j                  # (b, K)
                g = grad_logit[:, None] * diff          # (b, K)
                flat_idx_j = vals + j * 256
                np.add.at(grad_emb, flat_idx_j, g)
            grad_emb /= b

            # L2 regularization
            grad_linear += L2 * linear
            grad_emb += L2 * flat_emb

            # Adam update
            t += 1
            # bias
            m_bias = BETA1 * m_bias + (1 - BETA1) * grad_bias
            v_bias = BETA2 * v_bias + (1 - BETA2) * grad_bias * grad_bias
            m_hat = m_bias / (1 - BETA1 ** t)
            v_hat = v_bias / (1 - BETA2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            # linear
            m_lin = BETA1 * m_lin + (1 - BETA1) * grad_linear
            v_lin = BETA2 * v_lin + (1 - BETA2) * grad_linear * grad_linear
            m_hat = m_lin / (1 - BETA1 ** t)
            v_hat = v_lin / (1 - BETA2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + EPS)

            # embeddings
            m_emb = BETA1 * m_emb + (1 - BETA1) * grad_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * grad_emb * grad_emb
            m_hat = m_emb / (1 - BETA1 ** t)
            v_hat = v_emb / (1 - BETA2 ** t)
            flat_emb -= LR * m_hat / (np.sqrt(v_hat) + EPS)

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    with open(sys.argv[4], "wb") as f:
        f.write(header)
        f.write(np.array([bias], dtype=np.float32).tobytes())
        f.write(linear.astype("<f4").tobytes())
        f.write(flat_emb.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes. Output: 1 byte class (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D0001) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *emb = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = (float *)malloc(K * sizeof(float));
    if (!sum_vec) { fprintf(stderr, "malloc failed\n"); exit(3); }

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = bias;
        for (int j = 0; j < d; j++) {
            lin_sum += linear[(long)j * 256 + xi[j]];
        }

        memset(sum_vec, 0, K * sizeof(float));
        float sum_sq_norms = 0.0f;
        for (int j = 0; j < d; j++) {
            const float *e = emb + ((long)j * 256 + xi[j]) * K;
            for (int dim = 0; dim < K; dim++) {
                float v = e[dim];
                sum_vec[dim] += v;
                sum_sq_norms += v * v;
            }
        }
        float dot = 0.0f;
        for (int dim = 0; dim < K; dim++) dot += sum_vec[dim] * sum_vec[dim];
        float interaction = 0.5f * (dot - sum_sq_norms);
        float logit = lin_sum + interaction;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(sum_vec);
    return 0;
}
```