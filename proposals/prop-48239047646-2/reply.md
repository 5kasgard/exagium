```hypothesis
Family: label-fm (Factorization Machine with 8‑dim embeddings). 
Why: Adult is a tabular dataset where pairwise feature interactions are known to be predictive. A second‑order FM captures all pairwise interactions in O(d·K) time (d=14, K=8) and adds only ~32k parameters, keeping inference fast. It should beat the linear baseline (0.8524) while staying well below the cost of label‑gbdt. 
Failure: If dev accuracy ≤ 0.8524 or inference cost exceeds ~1000 Ir/item, the hypothesis does not hold.
```

```python
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 256, 600000, 50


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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters: linear weights (d,256), embeddings (d,256,K), bias
    w = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    v = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    m_b, v_b = np.float32(0.0), np.float32(0.0)
    t = 0

    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            # Gather weights and embeddings for the batch
            w_g = w[np.arange(d), xb.T].T                     # (B, d)
            v_g = v[np.arange(d), xb.T].transpose(1, 0, 2)    # (B, d, K)

            # Forward pass
            linear = bias + w_g.sum(axis=1)
            sum_v = v_g.sum(axis=1)                 # (B, K)
            sum_v_sq = (v_g ** 2).sum(axis=1)       # (B, K)
            interaction = 0.5 * ((sum_v ** 2).sum(axis=1) - sum_v_sq.sum(axis=1))
            logit = linear + interaction

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad_logit = (p - yb).astype(np.float32)    # (B,)

            # Gradients
            grad_bias = grad_logit.sum()
            grad_w = np.zeros_like(w)
            np.add.at(grad_w, (np.arange(d)[None, :].repeat(B, axis=0), xb), grad_logit[:, None])
            grad_v = np.zeros_like(v)
            np.add.at(grad_v,
                      (np.arange(d)[None, :].repeat(B, axis=0), xb, slice(None)),
                      grad_logit[:, None, None] * (sum_v[:, None, :] - v_g))

            # L2 regularization
            grad_w += L2 * w
            grad_v += L2 * v
            grad_bias += L2 * bias

            # Adam update
            t += 1
            beta1, beta2, eps = 0.9, 0.999, 1e-8

            m_b = beta1 * m_b + (1 - beta1) * grad_bias
            v_b = beta2 * v_b + (1 - beta2) * (grad_bias * grad_bias)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

            m_w = beta1 * m_w + (1 - beta1) * grad_w
            v_w = beta2 * v_w + (1 - beta2) * (grad_w * grad_w)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)

            m_v = beta1 * m_v + (1 - beta1) * grad_v
            v_v = beta2 * v_v + (1 - beta2) * (grad_v * grad_v)
            m_v_hat = m_v / (1 - beta1 ** t)
            v_v_hat = v_v / (1 - beta2 ** t)
            v -= LR * m_v_hat / (np.sqrt(v_v_hat) + eps)

    # Write weights.bin
    magic = 0x464D4C31  # "FML1"
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", bias)
    for j in range(d):
        for val in range(256):
            out += struct.pack("<f", w[j, val])
            for k in range(K):
                out += struct.pack("<f", v[j, val, k])
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14); output is one byte: class 0 or 1. */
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
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dimensions\n"); return 3; }

    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + K));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *w = p; p += (long)d * 256;
    const float *v = p; /* p += (long)d * 256 * K; */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int kk = 0; kk < K; kk++) { sum_v[kk] = 0.0f; sum_v_sq[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            long base_w = (long)j * 256 + val;
            linear += w[base_w];
            long base_v = ((long)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vjk = v[base_v + kk];
                sum_v[kk] += vjk;
                sum_v_sq[kk] += vjk * vjk;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_v[kk] * sum_v[kk] - sum_v_sq[kk];
        }
        interaction *= 0.5f;

        float logit = linear + interaction;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```