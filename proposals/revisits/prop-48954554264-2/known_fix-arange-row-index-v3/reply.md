```hypothesis
We propose a Factorization Machine (FM) family for tabular classification. FMs model all pairwise feature interactions via low-rank embeddings, which is known to work well on datasets like Adult with mixed categorical/ordinal features. With rank k=8, the model has ~32k parameters (biases + embeddings), trains fast with Adam, and inference is O(d*k) per item (d=14). We expect dev accuracy >0.8524 (label-linear) with similar or lower CPU cost. Failure: dev accuracy ≤0.8524 or instructions/item ≥719 (label-linear).
```

```python
"""Factorization Machine family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D3131, d, k, C; float32 bias[d*256], emb[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 30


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
    assert C == 2, "FM binary only"
    # convert labels to -1, 1
    y = 2 * y - 1  # -1 for class 0, 1 for class 1

    rng = np.random.default_rng(SEED)
    # parameters: bias[d, 256], emb[d, 256, K]
    bias = np.zeros((d, 256), dtype=np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    n = X.shape[0]
    # Adam state
    m_bias = np.zeros_like(bias)
    v_bias = np.zeros_like(bias)
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]  # (B, d)
            yb = y[idx]  # (B,)
            B = xb.shape[0]

            # forward
            # bias sum per example
            bias_sum = np.sum(bias[np.arange(d), xb.T], axis=0)  # (B,)
            # embedding sum per example per latent dim
            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v = emb[j, xb[:, j]]  # (B, K)
                sum_v += v
                sum_v_sq += v * v
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)  # (B,)
            logit = bias_sum + interaction  # (B,)

            # logistic loss gradient: dL/dlogit = -y * sigmoid(-y * logit)
            # sigmoid(-y * logit) = 1 / (1 + exp(y * logit))
            z = yb * logit
            sig = 1.0 / (1.0 + np.exp(z))
            grad_logit = -yb * sig  # (B,)

            # gradients
            # bias grad: for each feature j, value v, add grad_logit[b] to bias[j,v]
            grad_bias = np.zeros_like(bias)
            for j in range(d):
                np.add.at(grad_bias[j], xb[:, j], grad_logit)
            grad_bias += L2 * bias

            # emb grad: for each feature j, value v, add grad_logit[b] * (sum_v[b] - v) to emb[j,v]
            grad_emb = np.zeros_like(emb)
            for j in range(d):
                v = emb[j, xb[:, j]]  # (B, K)
                # sum_v - v is the sum of other features' embeddings
                other = sum_v - v  # (B, K)
                # multiply by grad_logit[:, None]
                g = grad_logit[:, None] * other  # (B, K)
                np.add.at(grad_emb[j], xb[:, j], g)
            grad_emb += L2 * emb

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * grad_bias
            v_bias = beta2 * v_bias + (1 - beta2) * grad_bias * grad_bias
            m_hat_bias = m_bias / (1 - beta1 ** t)
            v_hat_bias = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat_bias / (np.sqrt(v_hat_bias) + eps)
            # emb
            m_emb = beta1 * m_emb + (1 - beta1) * grad_emb
            v_emb = beta2 * v_emb + (1 - beta2) * grad_emb * grad_emb
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # write weights
    magic = 0x464D3131  # "FM11"
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (0 or 1). */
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
    if (nw < 16 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *bias = (const float *)(hd + 4);
    const float *emb = bias + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float bias_sum = 0.0f;
        for (int l = 0; l < K; l++) { sum_v[l] = 0.0f; sum_v_sq[l] = 0.0f; }
        for (int j = 0; j < d; j++) {
            int val = xi[j];
            bias_sum += bias[(long)j * 256 + val];
            const float *e = emb + ((long)j * 256 + val) * K;
            for (int l = 0; l < K; l++) {
                float v = e[l];
                sum_v[l] += v;
                sum_v_sq[l] += v * v;
            }
        }
        float interaction = 0.0f;
        for (int l = 0; l < K; l++) {
            float diff = sum_v[l] * sum_v[l] - sum_v_sq[l];
            interaction += diff;
        }
        interaction *= 0.5f;
        float logit = bias_sum + interaction;
        unsigned char best = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```