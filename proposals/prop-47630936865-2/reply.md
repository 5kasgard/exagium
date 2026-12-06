```hypothesis
Family: label-fm (factorization machine with per-class interaction embeddings).
Why: Adult is a tabular dataset where pairwise feature interactions (e.g., education × occupation) are known to be predictive. A factorization machine models all pairwise interactions via low-rank embeddings, adding only O(d*K*C) parameters and O(d*K*C) inference ops. With K=8 it should beat the linear baseline (0.8524) while staying far cheaper than label-mlp16.
Failure sign: dev accuracy ≤ 0.8524 or instructions/item > 2000.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Weights format (little-endian):
  magic=0x464D5F31, d, K, C (int32)
  linear:  d * 256 * C  float32
  embed:   d * 256 * C * K  float32
  bias:    C  float32
Training: Adam, logistic loss, L2 on both linear and embedding weights.
Deterministic seed=1, single thread.
"""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 100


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
    # linear weights: (d, 256, C)
    W_lin = rng.normal(0, 0.01, (d, 256, C)).astype(np.float32)
    # interaction embeddings: (d, 256, C, K)
    W_emb = rng.normal(0, 0.01, (d, 256, C, K)).astype(np.float32)
    bias = np.zeros(C, np.float32)

    # Adam state
    m_lin = np.zeros_like(W_lin); v_lin = np.zeros_like(W_lin)
    m_emb = np.zeros_like(W_emb); v_emb = np.zeros_like(W_emb)
    m_bias = np.zeros_like(bias); v_bias = np.zeros_like(bias)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)

            # Linear part: (B, C)
            lin = bias + np.sum(W_lin[np.arange(d), xb.T, :], axis=0).T

            # Interaction part per class:
            # sum_i v_i = (B, C, K)
            sum_emb = np.sum(W_emb[np.arange(d), xb.T, :, :], axis=0).transpose(1, 0, 2)
            # sum_i v_i^2 = (B, C, K)
            sum_emb_sq = np.sum(W_emb[np.arange(d), xb.T, :, :] ** 2, axis=0).transpose(1, 0, 2)
            # 0.5 * (|sum|^2 - sum|v|^2) -> (B, C)
            inter = 0.5 * (np.sum(sum_emb ** 2, axis=2) - np.sum(sum_emb_sq, axis=2))

            logits = lin + inter                     # (B, C)
            # softmax + cross-entropy gradient
            max_logit = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - max_logit)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(len(yb)), yb] -= 1.0
            grad = probs / len(yb)                   # (B, C)

            # Gradients
            # linear: for each feature j, value v, class c: sum over batch of grad[b, c]
            g_lin = np.zeros_like(W_lin)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(g_lin[j, :, c], vals, grad[:, c])
            g_lin += L2 * W_lin

            # embeddings: for each feature j, value v, class c, k: sum over batch of grad[b, c] * (sum_emb[b, c, k] - v_{j,v,c,k})
            g_emb = np.zeros_like(W_emb)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    g = grad[:, c]                                 # (B,)
                    # sum_emb for this class: (B, K)
                    se = sum_emb[:, c, :]
                    # v for this feature: (B, K)
                    v_j = W_emb[j, vals, c, :]
                    # contribution: g[:, None] * (se - v_j)
                    contrib = g[:, None] * (se - v_j)              # (B, K)
                    for k in range(K):
                        np.add.at(g_emb[j, :, c, k], vals, contrib[:, k])
            g_emb += L2 * W_emb

            g_bias = grad.sum(axis=0) + L2 * bias

            t += 1
            beta1, beta2 = 0.9, 0.999
            # Adam update
            for param, g, m, v in [(W_lin, g_lin, m_lin, v_lin),
                                    (W_emb, g_emb, m_emb, v_emb),
                                    (bias, g_bias, m_bias, v_bias)]:
                m *= beta1; m += (1 - beta1) * g
                v *= beta2; v += (1 - beta2) * g * g
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights
    out = struct.pack("<4i", 0x464D5F31, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += W_emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmax).
 * Weights layout (little-endian):
 *   magic=0x464D5F31, d, K, C (int32)
 *   linear: d * 256 * C  float32
 *   embed:  d * 256 * C * K  float32
 *   bias:   C  float32
 */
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
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + 4L * ((long)d * 256 * C + (long)d * 256 * C * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *lin = (const float *)(hd + 4);
    const float *emb = lin + (long)d * 256 * C;
    const float *bias = emb + (long)d * 256 * C * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * C * K);
    float *sum_emb_sq = malloc(sizeof(float) * C * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) logits[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) logits[c] += w[c];
        }

        // Interaction part
        memset(sum_emb, 0, sizeof(float) * C * K);
        memset(sum_emb_sq, 0, sizeof(float) * C * K);
        for (int j = 0; j < d; j++) {
            const float *v = emb + (((long)j * 256 + xi[j]) * C * K);
            for (int c = 0; c < C; c++) {
                for (int kk = 0; kk < K; kk++) {
                    float val = v[(long)c * K + kk];
                    sum_emb[(long)c * K + kk] += val;
                    sum_emb_sq[(long)c * K + kk] += val * val;
                }
            }
        }
        for (int c = 0; c < C; c++) {
            double dot_sum = 0.0, dot_sq = 0.0;
            for (int kk = 0; kk < K; kk++) {
                float s = sum_emb[(long)c * K + kk];
                dot_sum += (double)s * s;
                dot_sq += (double)sum_emb_sq[(long)c * K + kk];
            }
            logits[c] += 0.5f * (float)(dot_sum - dot_sq);
        }

        // Argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```