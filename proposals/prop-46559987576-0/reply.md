```hypothesis
Family: label-fm (Factorization Machine for label tasks). 
Why: FM models all pairwise interactions via low-rank embeddings (k=4), capturing non-linearities crucial for tabular data with mixed ordinal/categorical features. It adds only d*256*k parameters (≈14k) over a linear model, so inference stays O(d*k) per item — comparable to label-linear cost. With proper regularization, it should exceed label-linear accuracy (0.8524) and approach label-mlp16 (0.8591) at lower CPU cost. 
Failure: If dev accuracy ≤ 0.8524 or instructions/item > 2× label-linear (≈1500 Ir/item).
```

```python
"""Factorization Machine for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Encoding: each of the d=14 columns is a byte 0..255 (ordinal quantile bins or categorical indices).
Model: bias + linear weight per (col,val) + embedding vector per (col,val) of size k=4.
Interaction: 0.5 * sum_f ( (sum_i v_{i,f})^2 - sum_i v_{i,f}^2 ).
Binary classification: sigmoid(logit) -> class 1 if >0.5.
Exported weights: magic 0x464D4C31, d, k, C=2; float32 bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen a priori; could be tuned on last 20% of train.in)
K = 4                # embedding dimension
SEED = 1
LR = 0.01            # Adam learning rate
L2 = 1e-4            # L2 regularization on linear and embedding weights
BATCH = 256
EPOCHS = 10
ADAM_BETA1 = 0.9
ADAM_BETA2 = 0.999
ADAM_EPS = 1e-8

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
    assert C == 2, "Only binary classification supported"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters: bias (1), linear[d][256], embed[d][256][K]
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = 0.0, 0.0
    m_lin = np.zeros_like(linear)
    v_lin = np.zeros_like(linear)
    m_emb = np.zeros_like(embed)
    v_emb = np.zeros_like(embed)

    t = 0
    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s+BATCH]
            xb = X[idx]          # (b, d) uint8
            yb = y[idx]          # (b,) int64
            b = xb.shape[0]

            # Forward pass
            lin_sum = np.zeros(b, dtype=np.float32)
            S = np.zeros((b, K), dtype=np.float32)
            Q = np.zeros((b, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]                     # (b,)
                lin_sum += linear[j, vals]          # broadcast
                emb_j = embed[j, vals]              # (b, K)
                S += emb_j
                Q += emb_j * emb_j

            inter = 0.5 * np.sum(S * S - Q, axis=1)   # (b,)
            logit = bias + lin_sum + inter            # (b,)

            # Sigmoid and BCE gradient
            p = 1.0 / (1.0 + np.exp(-logit))          # (b,)
            grad_logit = (p - yb).astype(np.float32)  # (b,) dL/dlogit

            # Gradients
            g_bias = grad_logit.mean()
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                np.add.at(g_lin[j], vals, grad_logit)
                g_lin[j] /= b
                # embedding gradient
                # dL/demb = grad_logit[:,None] * (S - emb_j)  because d(inter)/demb_j = S - emb_j
                emb_j = embed[j, vals]
                g_emb_j = grad_logit[:, None] * (S - emb_j)
                np.add.at(g_emb[j], vals, g_emb_j)
                g_emb[j] /= b

            # L2 regularization gradients
            g_lin += L2 * linear
            g_emb += L2 * embed

            t += 1
            # Adam update
            # bias
            m_bias = ADAM_BETA1 * m_bias + (1 - ADAM_BETA1) * g_bias
            v_bias = ADAM_BETA2 * v_bias + (1 - ADAM_BETA2) * g_bias * g_bias
            m_bias_hat = m_bias / (1 - ADAM_BETA1 ** t)
            v_bias_hat = v_bias / (1 - ADAM_BETA2 ** t)
            bias -= LR * m_bias_hat / (np.sqrt(v_bias_hat) + ADAM_EPS)

            # linear
            m_lin = ADAM_BETA1 * m_lin + (1 - ADAM_BETA1) * g_lin
            v_lin = ADAM_BETA2 * v_lin + (1 - ADAM_BETA2) * g_lin * g_lin
            m_lin_hat = m_lin / (1 - ADAM_BETA1 ** t)
            v_lin_hat = v_lin / (1 - ADAM_BETA2 ** t)
            linear -= LR * m_lin_hat / (np.sqrt(v_lin_hat) + ADAM_EPS)

            # embed
            m_emb = ADAM_BETA1 * m_emb + (1 - ADAM_BETA1) * g_emb
            v_emb = ADAM_BETA2 * v_emb + (1 - ADAM_BETA2) * g_emb * g_emb
            m_emb_hat = m_emb / (1 - ADAM_BETA1 ** t)
            v_emb_hat = v_emb / (1 - ADAM_BETA2 ** t)
            embed -= LR * m_emb_hat / (np.sqrt(v_emb_hat) + ADAM_EPS)

    # Pack weights
    # magic, d, K, C
    header = struct.pack("<4i", 0x464D4C31, d, K, C)
    # bias (1), linear (d*256), embed (d*256*K) all float32 little-endian
    out = header
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()

    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes (d=14). Output is one byte: class index (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 bias, linear[d][256], embed[d][256][K]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d <= 0 || K <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (1L + (long)d * 256 * (1L + K));
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = p + 1 + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin_sum = 0.0f;
        float S[8];  // K <= 8 (we use K=4)
        float Q[8];
        for (int f = 0; f < K; f++) { S[f] = 0.0f; Q[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            uint8_t v = xi[j];
            lin_sum += linear[(long)j * 256 + v];
            const float *emb = embed + ((long)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = emb[f];
                S[f] += val;
                Q[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) inter += S[f] * S[f] - Q[f];
        inter *= 0.5f;

        float logit = bias + lin_sum + inter;
        float prob = 1.0f / (1.0f + expf(-logit));
        out_byte = (prob > 0.5f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```