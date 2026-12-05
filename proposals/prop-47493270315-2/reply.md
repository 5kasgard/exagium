```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where combinations (e.g., education×occupation) strongly predict income. This family adds only O(d·k) parameters over a linear model (d=14, k=8 → ~32k params) and inference costs O(d·k) operations per item, staying fast. If dev accuracy does not exceed label-linear (0.8524) or inference latency exceeds label-linear by >20%, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split: last 20% of train.in)
SEED = 1
K = 8                # embedding dimension
LR = 0.01            # Adam learning rate
L2 = 1e-4            # L2 regularization
BATCH = 256          # minibatch size
SAMPLES = 200000     # total samples to see (epochs = ceil(SAMPLES / n))
MAX_EPOCHS = 20      # hard cap on epochs
MAGIC = 0x464D3131   # 'FM11' in little-endian bytes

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
    assert C == 2, "FM family expects binary classification"

    # Load data: X is (n, d) uint8, y is (n,) int64 (0 or 1)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = rng.normal(0, 0.01, size=(d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)

    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    def forward_batch(idx):
        """idx: (B, d) uint8 -> returns logits (B,), sum_vec (B, K), used_emb (B, d, K)"""
        B = idx.shape[0]
        sum_vec = np.zeros((B, K), dtype=np.float32)
        sum_sq = np.zeros((B, K), dtype=np.float32)
        lin_sum = np.zeros(B, dtype=np.float32)
        used_emb = np.empty((B, d, K), dtype=np.float32)
        for f in range(d):
            vals = idx[:, f]  # (B,)
            w = linear[f, vals]  # (B,)
            e = embed[f, vals]   # (B, K)
            lin_sum += w
            sum_vec += e
            sum_sq += e * e
            used_emb[:, f, :] = e
        inter = 0.5 * (np.sum(sum_vec * sum_vec, axis=1) - np.sum(sum_sq, axis=1))
        logits = bias + lin_sum + inter
        return logits, sum_vec, used_emb

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(yb)

            logits, sum_vec, used_emb = forward_batch(xb)
            # logistic loss gradient: p - y
            p = 1.0 / (1.0 + np.exp(-logits))
            grad = (p - yb).astype(np.float32)  # (B,)

            # Gradients
            g_bias = np.mean(grad)
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            # For each feature, accumulate gradient contributions
            for f in range(d):
                vals = xb[:, f]  # (B,)
                # linear gradient
                np.add.at(g_lin[f], vals, grad)
                # embedding gradient: grad * (sum_vec - used_emb[:, f])
                # sum_vec is (B, K), used_emb[:, f] is (B, K)
                g_emb_f = grad[:, None] * (sum_vec - used_emb[:, f])  # (B, K)
                np.add.at(g_emb[f], vals, g_emb_f)

            # Add L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # linear
            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * (g_lin * g_lin)
            m_hat_lin = m_lin / (1 - beta1 ** t)
            v_hat_lin = v_lin / (1 - beta2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + eps)

            # embed
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_hat_emb = m_emb / (1 - beta1 ** t)
            v_hat_emb = v_emb / (1 - beta2 ** t)
            embed -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + eps)

    # Pack weights: magic, d, K, C, bias, linear[d*256], embed[d*256*K]
    header = struct.pack("<4i", MAGIC, d, K, C)
    bias_bytes = np.array([bias], dtype=np.float32).tobytes()
    linear_bytes = linear.astype("<f4").tobytes()
    embed_bytes = embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + bias_bytes + linear_bytes + embed_bytes)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for binary classification.
 * ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output record: 1 byte (class 0 or 1). */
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
    if (C != 2 || d != 14 || K <= 0) { fprintf(stderr, "bad header values\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_vec = malloc(sizeof(float) * K);
    float *sum_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = *bias;
        memset(sum_vec, 0, sizeof(float) * K);
        memset(sum_sq, 0, sizeof(float) * K);

        for (int f = 0; f < d; f++) {
            unsigned char val = xi[f];
            const float *emb = embed + ((long)f * 256 + val) * K;
            logit += linear[(long)f * 256 + val];
            for (int kk = 0; kk < K; kk++) {
                float v = emb[kk];
                sum_vec[kk] += v;
                sum_sq[kk] += v * v;
            }
        }
        float inter = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            inter += sum_vec[kk] * sum_vec[kk] - sum_sq[kk];
        }
        logit += 0.5f * inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```