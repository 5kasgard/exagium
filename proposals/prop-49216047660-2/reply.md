```hypothesis
Family: label-fm (Factorization Machine with per-class embeddings).
Why: Adult has strong pairwise feature interactions (e.g., education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions via low-rank factorization (K=8) with only O(d·K) inference cost. Two-class separate parameters allow asymmetric boundaries.
Failure signal: dev accuracy ≤ 0.8524 (label-linear) or Ir/item > 2000 (≈3× linear cost).
```

```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy. Exports per-class linear weights and K-dim interaction embeddings.
Format: magic 0x464D5F31, int32 d, K, C; then for each class: float32 linear[d][256], embed[d][256][K], bias."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, EPOCHS = 1, 0.01, 1e-4, 64, 100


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

    # Parameters per class: linear [d,256], embed [d,256,K], bias [1]
    linear = (rng.normal(0, 0.01, (C, d, 256))).astype(np.float32)
    embed = (rng.normal(0, 0.01, (C, d, 256, K))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    def zeros_like(p): return (np.zeros_like(p), np.zeros_like(p))
    state_lin = [zeros_like(linear[c]) for c in range(C)]
    state_emb = [zeros_like(embed[c]) for c in range(C)]
    state_bias = [zeros_like(bias[c:c+1]) for c in range(C)]

    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward
            lin_out = np.zeros((m, C), np.float32)
            sum_v = np.zeros((m, C, K), np.float32)
            sum_v2 = np.zeros((m, C, K), np.float32)
            for c in range(C):
                for j in range(d):
                    lv = linear[c, j, xb[:, j]]
                    lin_out[:, c] += lv
                    ev = embed[c, j, xb[:, j], :]  # (m, K)
                    sum_v[:, c, :] += ev
                    sum_v2[:, c, :] += ev * ev

            inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=2)  # (m, C)
            scores = lin_out + inter + bias  # (m, C)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = probs / m  # (m, C)

            # Gradients
            grad_lin = np.zeros_like(linear)
            grad_emb = np.zeros_like(embed)
            grad_bias = np.zeros_like(bias)

            for c in range(C):
                g = grad_scores[:, c]  # (m,)
                grad_bias[c] = g.sum()
                for j in range(d):
                    xj = xb[:, j]
                    # linear gradient
                    np.add.at(grad_lin[c, j], xj, g)
                    # embedding gradient
                    ev = embed[c, j, xj, :]  # (m, K)
                    sv = sum_v[:, c, :]      # (m, K)
                    # d(inter)/d ev = (sv - ev) * g[:,None]
                    g_emb = (sv - ev) * g[:, None]
                    np.add.at(grad_emb[c, j], xj, g_emb)

            # L2 regularization
            for c in range(C):
                grad_lin[c] += L2 * linear[c]
                grad_emb[c] += L2 * embed[c]

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            for c in range(C):
                # linear
                m1, v1 = state_lin[c]
                m1 *= beta1; m1 += (1 - beta1) * grad_lin[c]
                v1 *= beta2; v1 += (1 - beta2) * grad_lin[c] * grad_lin[c]
                linear[c] -= LR * (m1 / (1 - beta1 ** t)) / (np.sqrt(v1 / (1 - beta2 ** t)) + 1e-8)
                # embed
                m2, v2 = state_emb[c]
                m2 *= beta1; m2 += (1 - beta1) * grad_emb[c]
                v2 *= beta2; v2 += (1 - beta2) * grad_emb[c] * grad_emb[c]
                embed[c] -= LR * (m2 / (1 - beta1 ** t)) / (np.sqrt(v2 / (1 - beta2 ** t)) + 1e-8)
                # bias
                mb, vb = state_bias[c]
                mb *= beta1; mb += (1 - beta1) * grad_bias[c]
                vb *= beta2; vb += (1 - beta2) * grad_bias[c] * grad_bias[c]
                bias[c] -= LR * (mb / (1 - beta1 ** t)) / (np.sqrt(vb / (1 - beta2 ** t)) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    for c in range(C):
        out += linear[c].astype("<f4").tobytes()
        out += embed[c].astype("<f4").tobytes()
        out += bias[c:c+1].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (argmax of two scores). */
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
    if (nw < 16 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad header dims\n"); return 3; }

    size_t per_class = (size_t)d * 256 * (1 + K) + 1;  // linear + embed + bias
    size_t total_floats = (size_t)C * per_class;
    if (nw != 16 + (long)total_floats * 4) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *linear[2], *embed[2], *bias[2];
    for (int c = 0; c < C; c++) {
        linear[c] = p; p += d * 256;
        embed[c] = p; p += d * 256 * K;
        bias[c] = p; p += 1;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v2 = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score[2] = {bias[0][0], bias[1][0]};
        memset(sum_v, 0, sizeof(float) * C * K);
        memset(sum_v2, 0, sizeof(float) * C * K);

        for (int c = 0; c < C; c++) {
            for (int j = 0; j < d; j++) {
                unsigned char v = xi[j];
                score[c] += linear[c][j * 256 + v];
                const float *ev = embed[c] + (j * 256 + v) * K;
                for (int kk = 0; kk < K; kk++) {
                    float e = ev[kk];
                    sum_v[c * K + kk] += e;
                    sum_v2[c * K + kk] += e * e;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float sv = sum_v[c * K + kk];
                inter += sv * sv - sum_v2[c * K + kk];
            }
            score[c] += 0.5f * inter;
        }

        unsigned char best = (score[1] > score[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(sum_v);
    free(sum_v2);
    return 0;
}
```