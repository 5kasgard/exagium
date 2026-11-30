```hypothesis
Factorization Machine (FM) with low-rank embeddings for pairwise interactions. The Adult dataset mixes ordinal and categorical features; FMs model cross-feature effects without exploding parameters, which linear models miss and deep models overfit. With embedding dim k=8, inference is O(d*k) ≈ 112 FLOPs/item, far cheaper than GBDT/MLP. If dev accuracy ≤ label-linear (0.8524) or Ir/item ≥ label-mlp16 (2325), the family does not justify its complexity.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Weights format: magic 0x464D3130, d, k, C; float32 bias, linear[d*256], factor[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2, "FM binary only"
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Global feature indices: feature i (0..d-1) value v (0..255) -> idx = i*256 + v
    idx = X + np.arange(d, dtype=np.uint8) * 256  # (n, d)
    idx = idx.astype(np.int32)

    # Parameters
    linear = rng.normal(0, 0.01, size=(d * 256,)).astype(np.float32)
    factor = rng.normal(0, 0.01, size=(d * 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_fac, v_fac = np.zeros_like(factor), np.zeros_like(factor)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            batch_idx = order[s:s + BATCH]
            idb = idx[batch_idx]          # (b, d)
            yb = y[batch_idx]             # (b,)

            # Linear term: sum over features
            lin_term = linear[idb].sum(axis=1)  # (b,)

            # FM interaction: 0.5 * ( (sum v)^2 - sum v^2 ) per dimension, then sum over dims
            # factor[idb] shape (b, d, K)
            fac = factor[idb]  # (b, d, K)
            sum_v = fac.sum(axis=1)        # (b, K)
            sum_v2 = (fac * fac).sum(axis=1)  # (b, K)
            inter = 0.5 * ((sum_v * sum_v - sum_v2).sum(axis=1))  # (b,)

            score = bias + lin_term + inter  # (b,)
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)  # (b,)

            # Gradients
            # linear gradient: for each feature, add grad
            # We'll accumulate via scatter add
            g_lin = np.zeros_like(linear)
            np.add.at(g_lin, idb.ravel(), np.repeat(grad, d))
            g_lin += L2 * linear

            # factor gradient: for each active feature, derivative of inter w.r.t. factor[idx, k]
            # inter = 0.5 * sum_k ( (sum_v_k)^2 - sum_v2_k )
            # d inter / d v_{i,k} = sum_v_k - v_{i,k}
            # where sum_v_k = sum_j v_{j,k} over features j in example
            # So for each example, for each feature i, for each k: grad * (sum_v_k - v_{i,k})
            # We can compute sum_v per example (b, K), then expand to (b, d, K) and subtract fac.
            sum_v_exp = sum_v[:, np.newaxis, :]  # (b, 1, K)
            diff = sum_v_exp - fac               # (b, d, K)
            g_fac = grad[:, np.newaxis, np.newaxis] * diff  # (b, d, K)
            # Scatter add into factor gradient
            g_fac_flat = g_fac.reshape(-1, K)
            idx_flat = idb.ravel()
            g_fac_acc = np.zeros_like(factor)
            np.add.at(g_fac_acc, idx_flat, g_fac_flat)
            g_fac_acc += L2 * factor

            g_b = grad.sum()

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # factor
            m_fac = beta1 * m_fac + (1 - beta1) * g_fac_acc
            v_fac = beta2 * v_fac + (1 - beta2) * g_fac_acc * g_fac_acc
            m_hat = m_fac / (1 - beta1 ** t)
            v_hat = v_fac / (1 - beta2 ** t)
            factor -= LR * m_hat / (np.sqrt(v_hat) + eps)
            # bias
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
            m_hat = m_b / (1 - beta1 ** t)
            v_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    magic = 0x464D3130  # 'FM10'
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += factor.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x464D3130) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *factor = p + 1 + d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_v[32];  // K <= 32 for stack allocation; adjust if larger
    float sum_v2[32];
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias;
        // Linear term
        for (int j = 0; j < d; j++) {
            score += linear[j * 256 + xi[j]];
        }
        // FM interaction
        for (int kk = 0; kk < K; kk++) {
            sum_v[kk] = 0.0f;
            sum_v2[kk] = 0.0f;
        }
        for (int j = 0; j < d; j++) {
            const float *f = factor + (j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) {
                float v = f[kk];
                sum_v[kk] += v;
                sum_v2[kk] += v * v;
            }
        }
        for (int kk = 0; kk < K; kk++) {
            score += 0.5f * (sum_v[kk] * sum_v[kk] - sum_v2[kk]);
        }

        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```