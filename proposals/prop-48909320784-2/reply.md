```hypothesis
Factorization machine (FM) with shared embeddings (size 4) and per-class linear terms.
Captures pairwise feature interactions cheaply; should beat linear on mixed ordinal/categorical data.
Inference O(d*k) ~ 56 multiply-adds, similar speed to linear. Fails if dev accuracy ≤0.8524 or cost higher.
```
```python
"""Factorization machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM with shared embeddings (k=4) and per-class linear weights.
Adam lr=0.01, L2=1e-5, batch=256, epochs=20. Exports: magic, d, k, C, bias[C], linear[C][d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-5, 256, 20
MAGIC = 0x464D4C31  # "FML1"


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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.zeros(C, np.float32)
    linear = np.zeros((C, d, 256), np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    params = [bias, linear, embed]
    ms = [np.zeros_like(p) for p in params]
    vs = [np.zeros_like(p) for p in params]
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward
            scores = bias[None, :] + np.sum(linear[:, xb.T, np.arange(d)].transpose(2, 0, 1), axis=1)  # (m, C)
            # FM interaction: 0.5 * sum_k ( (sum_j v_jk)^2 - sum_j v_jk^2 )
            v = embed[np.arange(d)[:, None], xb.T]  # (d, m, K)
            S = v.sum(axis=0)  # (m, K)
            Q = (v * v).sum(axis=0)
            inter = 0.5 * ((S * S - Q).sum(axis=1))  # (m,)
            scores += inter[:, None]

            # Softmax and loss gradient
            max_s = scores.max(axis=1, keepdims=True)
            exp_s = np.exp(scores - max_s)
            probs = exp_s / exp_s.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = probs / m  # (m, C)

            # Gradients
            grad_bias = grad_scores.sum(axis=0).astype(np.float32)  # (C,)

            # Linear gradients: for each class, feature, value
            grad_linear = np.zeros_like(linear)
            for c in range(C):
                for j in range(d):
                    vals = xb[:, j]
                    np.add.at(grad_linear[c, j], vals, grad_scores[:, c])

            # Embedding gradients: dI/dv_j = S - v_j
            # grad_inter per example per feature per dim = (S - v) * grad_scores_sum_over_classes? Wait, interaction is added to all classes equally.
            # Since inter is added to each class score, dL/dv = sum_c (dL/dscores_c) * dscores_c/dv = (grad_scores.sum(axis=1)) * (S - v)
            grad_inter = grad_scores.sum(axis=1)  # (m,)
            grad_embed = np.zeros_like(embed)
            for j in range(d):
                vj = v[j]  # (m, K)
                Sj = S  # (m, K)
                factor = grad_inter[:, None]  # (m, 1)
                g = factor * (Sj - vj)  # (m, K)
                vals = xb[:, j]
                for dim in range(K):
                    np.add.at(grad_embed[j, :, dim], vals, g[:, dim])

            # L2 regularization on linear and embed (not bias)
            grad_linear += L2 * linear
            grad_embed += L2 * embed

            grads = [grad_bias, grad_linear, grad_embed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                ms[i] = beta1 * ms[i] + (1 - beta1) * gr
                vs[i] = beta2 * vs[i] + (1 - beta2) * (gr * gr)
                m_hat = ms[i] / (1 - beta1 ** t)
                v_hat = vs[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Pack weights
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: one byte class index (argmax). */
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
    if (C < 1 || C > 256 || d < 1 || K < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (C + (long)C * d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + C;
    const float *embed = linear + (long)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));
    float *S = malloc(K * sizeof(float));
    float *Q = malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int dim = 0; dim < K; dim++) { S[dim] = 0.0f; Q[dim] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char val = xi[j];
            for (int c = 0; c < C; c++)
                scores[c] += linear[((long)c * d + j) * 256 + val];
            const float *v = embed + ((long)j * 256 + val) * K;
            for (int dim = 0; dim < K; dim++) {
                float vd = v[dim];
                S[dim] += vd;
                Q[dim] += vd * vd;
            }
        }
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int dim = 0; dim < K; dim++) inter += 0.5f * (S[dim] * S[dim] - Q[dim]);
            scores[c] += inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```