```hypothesis
Propose a Factorization Machine family "label-fm". FMs capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data with categorical features (e.g., education × occupation). On Adult, this should beat the linear baseline (0.8524) while keeping inference cost O(d·k) ~ 14·8 operations, well below label-mlp16 (2325 Ir/item). If dev accuracy ≤ 0.8524 or Ir/item > 3000, the model fails its goal.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D0001, d, k, C; float32 bias[C], linear[d][256][C], embed[d][256][k][C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then fixed)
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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.zeros(C, np.float32)
    linear = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    embed = rng.normal(0, 0.01, (d, 256, K, C)).astype(np.float32)

    params = [bias, linear, embed]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0

    def forward(Xb):
        """Return logits (B, C)"""
        B = Xb.shape[0]
        logits = np.zeros((B, C), np.float32)
        for c in range(C):
            # linear part
            lin = bias[c] + np.sum(linear[np.arange(d), Xb.T, c], axis=0)  # (B,)
            # interaction part
            v_sum = np.zeros((B, K), np.float32)
            v_sq_sum = np.zeros((B, K), np.float32)
            for j in range(d):
                e = embed[j, Xb[:, j], :, c]  # (B, K)
                v_sum += e
                v_sq_sum += e * e
            inter = 0.5 * np.sum(v_sum * v_sum - v_sq_sum, axis=1)
            logits[:, c] = lin + inter
        return logits

    def loss_grad(logits, yb):
        """Cross-entropy gradient wrt logits: (B, C)"""
        B = logits.shape[0]
        # stable softmax
        lse = logits - logits.max(axis=1, keepdims=True)
        exp = np.exp(lse)
        probs = exp / exp.sum(axis=1, keepdims=True)
        probs[np.arange(B), yb] -= 1.0
        return probs / B  # (B, C)

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            Xb, yb = X[idx], y[idx]
            B = len(idx)

            logits = forward(Xb)
            g_logits = loss_grad(logits, yb)  # (B, C)

            # Gradients
            g_bias = np.zeros_like(bias)
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)

            for c in range(C):
                g_bias[c] = np.sum(g_logits[:, c])
                # linear gradient
                for j in range(d):
                    vals = Xb[:, j]
                    np.add.at(g_linear[j, :, c], vals, g_logits[:, c])
                # interaction gradient
                # compute v_sum per sample
                v_sum = np.zeros((B, K), np.float32)
                for j in range(d):
                    v_sum += embed[j, Xb[:, j], :, c]
                for j in range(d):
                    v_j = embed[j, Xb[:, j], :, c]  # (B, K)
                    # dL/dv_j = g_logits[:,c: c+1] * (v_sum - v_j)
                    grad_v = g_logits[:, c:c+1] * (v_sum - v_j)  # (B, K)
                    # accumulate into g_embed
                    np.add.at(g_embed[j, :, :, c], Xb[:, j], grad_v)

            # L2 regularization
            g_linear += L2 * linear
            g_embed += L2 * embed

            grads = [g_bias, g_linear, g_embed]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = 0.9 * m[i] + 0.1 * gr
                v[i] = 0.999 * v[i] + 0.001 * gr * gr
                m_hat = m[i] / (1 - 0.9 ** t)
                v_hat = v[i] / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights.bin
    magic = 0x464D0001
    header = struct.pack("<4i", magic, d, K, C)
    body = bias.astype("<f4").tobytes()
    body += linear.astype("<f4").tobytes()
    body += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights format: magic 0x464D0001, int32 d, k, C; float32 bias[C], linear[d][256][C], embed[d][256][k][C]. */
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
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    size_t bias_sz = C;
    size_t linear_sz = (size_t)d * 256 * C;
    size_t embed_sz = (size_t)d * 256 * K * C;
    size_t total_floats = bias_sz + linear_sz + embed_sz;
    if (nw != 16 + 4L * (long)total_floats) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + bias_sz;
    const float *embed = linear + linear_sz;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *v_sum = malloc(sizeof(float) * K);
    float *v_sq_sum = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            // linear part
            scores[c] = bias[c];
            for (int j = 0; j < d; j++) {
                scores[c] += linear[((size_t)j * 256 + xi[j]) * C + c];
            }
            // interaction part
            memset(v_sum, 0, K * sizeof(float));
            memset(v_sq_sum, 0, K * sizeof(float));
            for (int j = 0; j < d; j++) {
                const float *e = embed + (((size_t)j * 256 + xi[j]) * K + (size_t)0) * C + c;
                for (int f = 0; f < K; f++) {
                    float val = e[f * C];
                    v_sum[f] += val;
                    v_sq_sum[f] += val * val;
                }
            }
            float inter = 0.0f;
            for (int f = 0; f < K; f++) {
                inter += v_sum[f] * v_sum[f] - v_sq_sum[f];
            }
            scores[c] += 0.5f * inter;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```