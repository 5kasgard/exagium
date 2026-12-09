```hypothesis
Factorization Machine (label-fm) captures all pairwise feature interactions via low-rank embeddings, crucial for Adult (education×occupation, marital-status×sex, etc.). At k=8, ~32K params, O(d·k) inference (~300 FLOPs/item) should beat linear (0.8524) and approach GBDT (0.8664) at <1500 Ir/item. Failure: dev accuracy ≤0.8524 or Ir/item >1500.
```
```python
"""Factorization Machine for tabular label tasks: ./train.py card.json train.in train.key weights.bin
Input bytes are per-column indices (ordinal: quantile bin 0-255, categorical: category index 0-255).
Model: logit = bias + Σ_j W[j][x_j] + ½ Σ_dim[(Σ_j E[j][x_j][dim])² - Σ_j E[j][x_j][dim]²]
Binary classification with logistic loss. Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(300000/n)).
Weights: int32 magic 0x464D0001, d, k, C; float32 bias, W[d][256], E[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.array([math.log(y.mean() / (1 - y.mean() + 1e-12))], dtype=np.float32)
    W = np.zeros((d, 256), dtype=np.float32)
    # Xavier init for embeddings
    scale = math.sqrt(6.0 / (256 + K))
    E = rng.uniform(-scale, scale, (d, 256, K)).astype(np.float32)

    params = [bias, W, E]
    shapes = [p.shape for p in params]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward
            # Linear part
            lin = bias[0] + np.sum(W[np.arange(d)[:, None], xb.T], axis=0)  # (m,)
            # Interaction part via FM trick
            # E_x: (m, d, K)
            E_x = E[np.arange(d)[:, None, None], xb.T[:, :, None], :]  # (d, m, K) -> transpose to (m, d, K)
            E_x = np.transpose(E_x, (1, 0, 2))
            sum_E = np.sum(E_x, axis=1)           # (m, K)
            sum_E_sq = np.sum(E_x * E_x, axis=1)  # (m, K)
            inter = 0.5 * np.sum(sum_E * sum_E - sum_E_sq, axis=1)  # (m,)
            logit = lin + inter

            # Logistic loss gradient
            p = sigmoid(logit)
            g = (p - yb).astype(np.float32)  # (m,)

            # Gradients
            g_bias = g.mean()
            # W gradient: for each feature j, value v, average g over examples where x_j=v
            g_W = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_W[j], vals, g)
            g_W /= m
            g_W += L2 * W

            # E gradient: for each feature j, value v, dim: g * (sum_E[dim] - E[j,v,dim])
            g_E = np.zeros_like(E)
            for j in range(d):
                vals = xb[:, j]
                # sum_E is (m, K), E[j, vals] is (m, K)
                diff = sum_E - E[j, vals]  # (m, K)
                # g[:, None] * diff is (m, K), accumulate per value
                for dim in range(K):
                    np.add.at(g_E[j, :, dim], vals, g * diff[:, dim])
            g_E /= m
            g_E += L2 * E

            grads = [np.array([g_bias], dtype=np.float32), g_W, g_E]

            # Adam update
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m_, v_ = state[i]
                m_ *= 0.9; m_ += 0.1 * gr
                v_ *= 0.999; v_ += 0.001 * gr * gr
                m_hat = m_ / (1 - 0.9 ** t)
                v_hat = v_ / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    # magic, d, k, C
    out = struct.pack("<4i", 0x464D0001, d, K, C)
    out += bias.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += E.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (column indices). Output: 1 byte class (0/1). */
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
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + 1;
    const float *E = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_E = malloc(sizeof(float) * K);
    float *sum_E_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = bias[0];
        for (int dim = 0; dim < K; dim++) { sum_E[dim] = 0.0f; sum_E_sq[dim] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int v = xi[j];
            lin += W[(long)j * 256 + v];
            const float *e = E + ((long)j * 256 + v) * K;
            for (int dim = 0; dim < K; dim++) {
                float ev = e[dim];
                sum_E[dim] += ev;
                sum_E_sq[dim] += ev * ev;
            }
        }

        float inter = 0.0f;
        for (int dim = 0; dim < K; dim++) {
            float se = sum_E[dim];
            inter += se * se - sum_E_sq[dim];
        }
        inter *= 0.5f;

        float logit = lin + inter;
        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```