```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong feature interactions (e.g., education × occupation) that linear models miss. A rank-8 FM adds only ~32k parameters (vs. 160k for mlp16) and computes pairwise interactions in O(d·f) per item, keeping inference fast. If dev accuracy ≤ label-linear (0.8524), it means interactions aren't captured or rank is too low.
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-threaded, stdlib+numpy only.
Model: bias + sum_j linear[j][x_j] + 0.5 * sum_k ( (sum_j factor[j][x_j][k])^2 - sum_j factor[j][x_j][k]^2 )
Exports: int32 magic 0x464D3132, d, f; float32 linear[d][256], factor[d][256][f], bias."""
import json, math, struct, sys

import numpy as np

F = 8                 # factorization rank
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-5, 256, 50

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
    # parameters
    linear = np.zeros((d, 256), dtype=np.float32)
    factor = rng.normal(0, 1.0 / math.sqrt(F), size=(d, 256, F)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_fac, v_fac = np.zeros_like(factor), np.zeros_like(factor)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            bsz = len(idx)

            # forward
            lin_term = bias + np.sum(linear[np.arange(d), xb.T], axis=0)   # (b,)
            fac_sum = np.sum(factor[np.arange(d), xb.T], axis=0)           # (b, F)
            fac_sq_sum = np.sum(factor[np.arange(d), xb.T] ** 2, axis=0)   # (b, F)
            inter = 0.5 * np.sum(fac_sum ** 2 - fac_sq_sum, axis=1)        # (b,)
            logits = lin_term + inter                                      # (b,)

            # logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)    # (b,)

            # gradients
            # linear: for each feature j, value v, add grad[i] to linear[j, v]
            g_lin = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_lin[j], xb[:, j], grad)
            g_lin += L2 * linear

            # factor: for each feature j, value v, for each k: grad[i] * (fac_sum[i,k] - factor[j,v,k])
            g_fac = np.zeros_like(factor)
            for j in range(d):
                vals = xb[:, j]
                for k in range(F):
                    # fac_sum[:,k] - factor[j, vals, k]
                    diff = fac_sum[:, k] - factor[j, vals, k]
                    np.add.at(g_fac[j, :, k], vals, grad * diff)
            g_fac += L2 * factor

            g_b = np.float32(np.sum(grad))

            # Adam update
            t += 1
            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            m_hat = m_lin / (1 - beta1 ** t)
            v_hat = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # factor
            m_fac = beta1 * m_fac + (1 - beta1) * g_fac
            v_fac = beta2 * v_fac + (1 - beta2) * g_fac * g_fac
            m_hat = m_fac / (1 - beta1 ** t)
            v_hat = v_fac / (1 - beta2 ** t)
            factor -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # bias
            m_b = beta1 * m_b + (1 - beta1) * g_b
            v_b = beta2 * v_b + (1 - beta2) * g_b * g_b
            m_hat = m_b / (1 - beta1 ** t)
            v_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D3132  # "FM12"
    hdr = struct.pack("<3i", magic, d, F)
    out = hdr + linear.astype("<f4").tobytes() + factor.astype("<f4").tobytes() + np.array([bias], dtype="<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (nw < 12 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2];
    if (d <= 0 || F <= 0 || d > 256 || F > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12L + 4L * d * 256 * (1 + F) + 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 3);
    const float *factor = linear + (long)d * 256;
    const float bias = factor[(long)d * 256 * F];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *fac_sum = (float *)malloc(sizeof(float) * F);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_term = bias;
        for (int f = 0; f < F; f++) fac_sum[f] = 0.0f;

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin_term += linear[(long)j * 256 + v];
            const float *fac_row = factor + ((long)j * 256 + v) * F;
            for (int f = 0; f < F; f++) fac_sum[f] += fac_row[f];
        }

        float inter = 0.0f;
        for (int f = 0; f < F; f++) {
            float sq = 0.0f;
            for (int j = 0; j < d; j++) {
                int v = xi[j];
                float w = factor[((long)j * 256 + v) * F + f];
                sq += w * w;
            }
            inter += fac_sum[f] * fac_sum[f] - sq;
        }
        inter *= 0.5f;

        float logit = lin_term + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    free(fac_sum);
    return 0;
}
```