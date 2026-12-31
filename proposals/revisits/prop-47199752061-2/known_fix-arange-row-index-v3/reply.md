```hypothesis
We propose a factorization machine (label-fm) family. It models all pairwise feature interactions via low-rank embeddings (k=8), which is known to work well on tabular data with mixed categorical/numerical features like Adult. The model remains fast at inference: O(d*k) operations per item (d=14, k=8) plus a small linear term. It should beat label-linear (0.8524) by capturing non-linear interactions while keeping CPU cost low. If dev accuracy does not exceed label-linear or if inference cost (Ir/item) exceeds label-linear by more than 2x, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x464D3131, int32 d, k, C; float32 bias; float32 linear[d*256]; float32 embed[d*256*k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on tuning split (last 20% of train.in)
K = 8                # embedding dimension
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 256
EPOCHS = 10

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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    C = card["classes"]
    assert C == 2, "Only binary classification supported"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Gather embeddings and linear weights for the batch
            # emb_b: (B, d, K)
            emb_b = embed[np.arange(d), xb.T].transpose(1, 0, 2)
            # lin_b: (B, d)
            lin_b = linear[np.arange(d), xb.T].T

            # FM interaction: 0.5 * ( (sum_v)^2 - sum(v^2) )
            sum_v = emb_b.sum(axis=1)                 # (B, K)
            sum_v2 = (emb_b**2).sum(axis=1)           # (B, K)
            interaction = 0.5 * ((sum_v**2 - sum_v2).sum(axis=1))  # (B,)

            linear_term = lin_b.sum(axis=1)           # (B,)
            logit = bias + linear_term + interaction  # (B,)

            # Sigmoid and gradient
            p = 1.0 / (1.0 + np.exp(-logit))
            grad = (p - yb).astype(np.float32)        # (B,)

            # Gradients
            g_bias = grad.sum()
            # linear gradient: for each feature j, value v, sum grad over examples where xb[:,j]==v
            g_lin = np.zeros_like(linear)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(g_lin[j], vals, grad)
            # embedding gradient: for each example, each feature j, (sum_v[b] - emb_b[b,j]) * grad[b]
            g_emb = np.zeros_like(embed)
            for j in range(d):
                vals = xb[:, j]
                # (B, K) * (B, 1) -> (B, K)
                diff = (sum_v - emb_b[:, j]) * grad[:, None]
                np.add.at(g_emb[j], vals, diff)

            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed

            # Adam updates
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_bias_hat = m_bias / (1 - beta1**t)
            v_bias_hat = v_bias / (1 - beta2**t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            m_lin_hat = m_lin / (1 - beta1**t)
            v_lin_hat = v_lin / (1 - beta2**t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + eps)

            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_emb_hat = m_emb / (1 - beta1**t)
            v_emb_hat = v_emb / (1 - beta2**t)
            embed -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + eps)

    # Write weights.bin
    # Header: magic, d, k, C
    header = struct.pack("<4i", 0x464D3131, d, K, C)
    # bias (float32), linear (d*256 float32), embed (d*256*K float32)
    out = header
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype(np.float32).tobytes()
    out += embed.astype(np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d from header). Output record: 1 byte class (0 or 1).
 * Weights format: magic 0x464D3131, int32 d, k, C; float32 bias; float32 linear[d*256]; float32 embed[d*256*k]. */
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
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expected %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = bias[0];
        float sum_v[16];  // K <= 16 (we use 8)
        float sum_v2[16];
        for (int u = 0; u < K; u++) { sum_v[u] = 0.0f; sum_v2[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            logit += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_v[u] += val;
                sum_v2[u] += val * val;
            }
        }

        float interaction = 0.0f;
        for (int u = 0; u < K; u++) {
            interaction += sum_v[u] * sum_v[u] - sum_v2[u];
        }
        logit += 0.5f * interaction;

        out_byte = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```