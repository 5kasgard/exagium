```hypothesis
Factorization Machine (FM) with rank-4 embeddings captures pairwise feature interactions that are crucial for tabular data like Adult. The O(d·K) inference trick (sum-vectors) keeps CPU cost near linear models. If dev accuracy ≤ 0.8524 (label-linear) or instructions/item ≥ 2325 (label-mlp16), the approach does not justify its complexity.
```

```python
"""Factorization Machine family for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3132, d, C, K; float32 bias[C], W[C][d][256], V[C][d][256][K]."""
import json, math, struct, sys

import numpy as np

SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
EPOCHS = 20
K = 4  # embedding rank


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
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # Parameters
    bias = np.zeros(C, dtype=np.float32)
    W = np.zeros((C, d, 256), dtype=np.float32)
    V = np.zeros((C, d, 256, K), dtype=np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    idx = np.arange(n)
    for _ in range(EPOCHS):
        rng.shuffle(idx)
        for s in range(0, n, BATCH):
            batch_idx = idx[s:s + BATCH]
            Xb = X[batch_idx]
            yb = y[batch_idx]
            bs = Xb.shape[0]

            # Forward for both classes
            scores = np.zeros((C, bs), dtype=np.float32)
            sum_v = np.zeros((C, bs, K), dtype=np.float32)
            sum_sq = np.zeros((C, bs, K), dtype=np.float32)

            for c in range(C):
                scores[c] = bias[c]
                for i in range(d):
                    w = W[c, i, Xb[:, i]]
                    scores[c] += w
                    v = V[c, i, Xb[:, i]]  # (bs, K)
                    sum_v[c] += v
                    sum_sq[c] += v * v
                scores[c] += 0.5 * np.sum(sum_v[c] * sum_v[c] - sum_sq[c], axis=1)

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=0, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=0, keepdims=True)
            probs[yb, np.arange(bs)] -= 1.0
            probs /= bs  # dL/dscores

            # Gradients
            g_bias = probs.sum(axis=1)
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)

            for c in range(C):
                dc = probs[c]  # (bs,)
                # bias
                # already in g_bias[c]
                # W and V
                for i in range(d):
                    xi = Xb[:, i]
                    np.add.at(g_W[c, i], xi, dc)
                    v = V[c, i, xi]
                    grad_v = dc[:, None] * (sum_v[c] - v)
                    np.add.at(g_V[c, i], xi, grad_v)

            # L2 regularization
            g_bias += L2 * bias
            g_W += L2 * W
            g_V += L2 * V

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    magic = 0x464D3132  # 'FM12'
    out = struct.pack("<4i", magic, d, C, K)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (uint8). Output: one byte class index. */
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
    if (nw < 16 || hd[0] != 0x464D3132) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C != 2 || K != 4 || d != 14) { fprintf(stderr, "unexpected dims\n"); return 3; }

    size_t expected = 16
        + (size_t)C * sizeof(float)                           // bias
        + (size_t)C * d * 256 * sizeof(float)                 // W
        + (size_t)C * d * 256 * K * sizeof(float);            // V
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;
    const float *V = W + (size_t)C * d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -INFINITY;
        unsigned char best_class = 0;

        for (int c = 0; c < C; c++) {
            float score = bias[c];
            float sum_v[4] = {0};
            float sum_sq[4] = {0};

            for (int j = 0; j < d; j++) {
                int val = xi[j];
                const float *w_ptr = W + ((size_t)c * d * 256 + j * 256 + val);
                score += *w_ptr;

                const float *v_ptr = V + ((size_t)c * d * 256 * K + j * 256 * K + val * K);
                for (int kk = 0; kk < K; kk++) {
                    float v = v_ptr[kk];
                    sum_v[kk] += v;
                    sum_sq[kk] += v * v;
                }
            }
            for (int kk = 0; kk < K; kk++) {
                score += 0.5f * (sum_v[kk] * sum_v[kk] - sum_sq[kk]);
            }
            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```