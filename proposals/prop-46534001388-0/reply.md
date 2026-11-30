```hypothesis
We propose a Factorization Machine family "label-fm" (binary FM with k=8). It models pairwise interactions via low-rank embeddings, which are highly effective on tabular data like Adult. The model adds only O(d*k) parameters and inference cost over linear, while capturing feature crosses that linear models miss. We expect it to beat label-linear (0.8524) on dev, approaching label-mlp16 (0.8591), with inference cost ~1500 Ir/item. If dev accuracy ≤ 0.855, the FM does not provide sufficient gain.
```

```python
"""Factorization Machine family for binary label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encodes ordinal as z-scored, categorical as one-hot over training values.
Learns a binary FM: score = bias + linear + 0.5*sum_f((sum_j v_{j,f})^2 - sum_j v_{j,f}^2).
Exports per-byte lookup tables: magic 0x464D4C31, d, k, C; float32 bias, T[d][256][1+k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100
K = 8          # factor dimension
MAGIC = 0x464D4C31  # 'FML1' little-endian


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "This family only supports binary classification"

    rng = np.random.default_rng(SEED)

    # Build encoders per column (same as label-linear)
    enc = []
    dims = []
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            # normalized value for each byte 0..255
            E = ((np.arange(256, dtype=np.float64) - mu) / sd)[:, None]
            enc.append(E.astype(np.float32))
            dims.append(1)
        else:
            vals = np.unique(X[:, j])
            E = np.zeros((256, len(vals)), dtype=np.float32)
            E[vals, np.arange(len(vals))] = 1.0
            enc.append(E)
            dims.append(len(vals))

    # Concatenated feature matrix Z (n x total_dim)
    total_dim = sum(dims)
    Z = np.concatenate([E[X[:, j]] for j, E in enumerate(enc)], axis=1).astype(np.float32)
    n = Z.shape[0]

    # Slices for each column in the concatenated feature space
    slices = []
    start = 0
    for dim in dims:
        slices.append(slice(start, start + dim))
        start += dim

    # Model parameters: M (total_dim x D) where D = 1 + K
    D = 1 + K
    # Xavier-like init for linear part, small for factors
    M = rng.normal(0, math.sqrt(6.0 / total_dim), size=(total_dim, D)).astype(np.float32)
    M[:, 1:] *= 0.01  # factors start smaller
    bias = np.float32(0.0)

    # Adam state
    m_M = np.zeros_like(M)
    v_M = np.zeros_like(M)
    m_b = np.float32(0.0)
    v_b = np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z = Z[idx]          # batch x total_dim
            yy = y[idx]         # batch
            bsz = len(yy)

            # Forward pass column-wise to compute interaction terms
            sum_t = np.zeros((bsz, D), dtype=np.float32)
            sum_t_sq = np.zeros((bsz, D), dtype=np.float32)
            for j in range(d):
                z_j = z[:, slices[j]]          # batch x dim_j
                t_j = z_j @ M                   # batch x D
                sum_t += t_j
                sum_t_sq += t_j * t_j

            linear_sum = sum_t[:, 0]
            factor_sum = sum_t[:, 1:]
            factor_sq_sum = sum_t_sq[:, 1:]
            interaction = 0.5 * np.sum(factor_sum * factor_sum - factor_sq_sum, axis=1)
            score = bias + linear_sum + interaction

            # Binary cross-entropy gradient
            p = 1.0 / (1.0 + np.exp(-score))
            g = (p - yy).astype(np.float32)    # batch

            # Gradients for bias and M
            db = g.mean()
            dM = np.zeros_like(M)

            # Gradient for each column
            for j in range(d):
                z_j = z[:, slices[j]]
                t_j = z_j @ M
                dt_j = np.zeros((bsz, D), dtype=np.float32)
                dt_j[:, 0] = g
                for f in range(K):
                    dt_j[:, f + 1] = g * (factor_sum[:, f] - t_j[:, f + 1])
                dM += (z_j.T @ dt_j) / bsz

            # L2 regularization
            dM += L2 * M
            db += L2 * bias

            # Adam update
            t += 1
            # bias
            m_b = beta1 * m_b + (1 - beta1) * db
            v_b = beta2 * v_b + (1 - beta2) * db * db
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)
            # M
            m_M = beta1 * m_M + (1 - beta1) * dM
            v_M = beta2 * v_M + (1 - beta2) * dM * dM
            m_M_hat = m_M / (1 - beta1 ** t)
            v_M_hat = v_M / (1 - beta2 ** t)
            M -= LR * m_M_hat / (np.sqrt(v_M_hat) + eps)

    # Build per-byte lookup tables T[j][v] = enc_j[v] @ M  (shape d x 256 x D)
    T = np.empty((d, 256, D), dtype=np.float32)
    for j in range(d):
        T[j] = enc[j] @ M

    # Write weights.bin
    # Header: magic, d, K, C (all int32)
    # Then bias (float32), then T as flat float32 array (d*256*D)
    header = struct.pack("<4i", MAGIC, d, K, C)
    body = struct.pack("<f", bias) + T.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1).
 * Weights format: int32 magic(0x464D4C31), d, k, C; float32 bias; float32 T[d][256][1+k]. */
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
    if (C != 2 || K < 1 || K > 64 || d < 1 || d > 256) { fprintf(stderr, "bad header values\n"); return 3; }
    int D = 1 + K;
    long expected = 16L + 4L * (1L + (long)d * 256 * D);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *T = bias + 1;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = *bias;
        float factor_sum[64] = {0};
        float factor_sq_sum[64] = {0};

        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * D;
            score += t[0];
            for (int f = 0; f < K; f++) {
                float w = t[1 + f];
                factor_sum[f] += w;
                factor_sq_sum[f] += w * w;
            }
        }
        for (int f = 0; f < K; f++) {
            score += 0.5f * (factor_sum[f] * factor_sum[f] - factor_sq_sum[f]);
        }
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```