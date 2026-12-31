```hypothesis
Family: label-fm (factorization machine). Adult has many categorical features where pairwise interactions (e.g., education×occupation) are predictive. A degree-2 FM with small embeddings (k=8) captures these interactions with O(d·k) inference cost, beating linear models while staying fast. If dev accuracy does not exceed label-linear (0.8524), the interactions are either not useful or the embedding size is too small.
```
```python
"""Factorization Machine for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3131, d, k, C, w0, W_lin[d*256], V[d*256*k] (all float32 LE)."""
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
    d = X.shape[1]
    C = card["classes"]
    assert C == 2
    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.float32(0.0)
    W_lin = np.zeros((d, 256), dtype=np.float32)
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W_lin), np.zeros_like(W_lin)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    n = X.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Linear term: w0 + sum_j W_lin[j, xb[:,j]]
            lin = w0 + np.sum(W_lin[np.arange(d), xb.T], axis=0)   # (B,)

            # Embeddings sum and square sum
            # V_gather: (d, B, K)
            V_gather = V[np.arange(d), xb.T]
            sum_V = np.sum(V_gather, axis=0)           # (B, K)
            sum_V_sq = np.sum(V_gather * V_gather, axis=0)  # (B, K)
            inter = 0.5 * np.sum(sum_V * sum_V - sum_V_sq, axis=1)  # (B,)

            logit = lin + inter
            # Sigmoid and gradient
            z = 1.0 / (1.0 + np.exp(-logit)).astype(np.float32)
            g = (z - yb).astype(np.float32) / B   # (B,)

            # Gradients
            grad_w0 = np.sum(g)
            # grad_W_lin: (d, 256)
            grad_W = np.zeros_like(W_lin)
            for j in range(d):
                np.add.at(grad_W[j], xb[:, j], g)
            grad_W += L2 * W_lin

            # grad_V: (d, 256, K)
            grad_V = np.zeros_like(V)
            # For each feature j, gradient for value v is g_i * (sum_V_i - V_jv)
            # We can compute per sample and accumulate.
            for j in range(d):
                vals = xb[:, j]   # (B,)
                V_jv = V[j, vals]  # (B, K)
                # g[:, None] * (sum_V - V_jv) -> (B, K)
                gV = g[:, None] * (sum_V - V_jv)
                np.add.at(grad_V[j], vals, gV)
            grad_V += L2 * V

            # Adam updates
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * grad_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * grad_w0 * grad_w0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * grad_W
            v_W = beta2 * v_W + (1 - beta2) * grad_W * grad_W
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W_lin -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * grad_V
            v_V = beta2 * v_V + (1 - beta2) * grad_V * grad_V
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights
    magic = 0x464D3131
    out = struct.pack("<4i", magic, d, K, C)
    out += struct.pack("<f", w0)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (0 or 1). */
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
    if (nw < 20 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 20L + 4L * d * 256 * (1L + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W_lin = p + 1;
    const float *V = W_lin + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float sum_V[16], sum_V_sq[16];  // K <= 16

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int l = 0; l < K; l++) { sum_V[l] = 0.0f; sum_V_sq[l] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += W_lin[(long)j * 256 + v];
            const float *vemb = V + ((long)j * 256 + v) * K;
            for (int l = 0; l < K; l++) {
                float val = vemb[l];
                sum_V[l] += val;
                sum_V_sq[l] += val * val;
            }
        }

        float inter = 0.0f;
        for (int l = 0; l < K; l++) {
            inter += sum_V[l] * sum_V[l] - sum_V_sq[l];
        }
        inter *= 0.5f;

        float logit = lin + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        unsigned char best = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```