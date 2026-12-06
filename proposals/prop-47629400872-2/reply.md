```hypothesis
Family: label-fm (Factorization Machine). Adult income has strong pairwise interactions (education×occupation, marital-status×relationship) that linear models miss. FM captures all pairwise interactions via low-rank embeddings (k=4) with O(d²k) inference. Fixed hyperparams: k=4, lr=0.01, L2=1e-4, batch=256, epochs=30, seed=1. Model ~70KB. Failure if dev accuracy ≤0.8524 (label-linear) or Ir/item ≥1000.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
FM with k=4 latent factors, Adam lr=0.01, L2=1e-4, batch=256, epochs=30, seed=1.
Exported as: int32 magic 0x464D3100, d, k, C; float32 w0, W[d][256], V[d][256][k]."""
import json, math, struct, sys

import numpy as np

K, SEED, LR, L2, BATCH, EPOCHS = 4, 1, 0.01, 1e-4, 256, 30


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
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # FM parameters
    w0 = np.float32(0.0)
    W = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    V = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    y_f = y.astype(np.float32)

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            B = len(idx)
            xb = X[idx]          # (B, d)
            yb = y_f[idx]        # (B,)

            # Gather embeddings
            V_batch = np.empty((B, d, K), dtype=np.float32)
            W_batch = np.empty((B, d), dtype=np.float32)
            for j in range(d):
                xj = xb[:, j]
                V_batch[:, j, :] = V[j, xj, :]
                W_batch[:, j] = W[j, xj]

            # FM forward
            sum_v = V_batch.sum(axis=1)                 # (B, K)
            sum_v_sq = (V_batch ** 2).sum(axis=1)       # (B, K)
            interaction = 0.5 * ((sum_v ** 2 - sum_v_sq).sum(axis=1))  # (B,)
            linear = w0 + W_batch.sum(axis=1)           # (B,)
            score = linear + interaction                # (B,)

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-score))
            d_score = p - yb                            # (B,)

            # Gradients
            dw0 = d_score.sum()
            dW = np.zeros_like(W)
            dV = np.zeros_like(V)

            for j in range(d):
                xj = xb[:, j]
                dW[j] += np.bincount(xj, weights=d_score, minlength=256)
                for f in range(K):
                    term = d_score * (sum_v[:, f] - V[j, xj, f])
                    dV[j, :, f] += np.bincount(xj, weights=term, minlength=256)

            # Average and regularize
            dw0 /= B
            dW /= B
            dV /= B
            dW += L2 * W
            dV += L2 * V

            # Adam update
            t += 1
            # w0
            m_w0 = beta1 * m_w0 + (1 - beta1) * dw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * dw0 * dw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * dW
            v_W = beta2 * v_W + (1 - beta2) * dW * dW
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * dV
            v_V = beta2 * v_V + (1 - beta2) * dV * dV
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Save weights
    magic = 0x464D3100
    hdr = struct.pack("<4i", magic, d, K, C)
    out = hdr + struct.pack("<f", w0) + W.astype("<f4").tobytes() + V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0 or 1).
 * Weights: magic 0x464D3100, d, k, C; float32 w0, W[d][256], V[d][256][k]. */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K < 1 || d != 14) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4 + 4L * d * 256 * (1 + K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *W = p + 1;
    const float *V = W + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        for (int j = 0; j < d; j++) score += W[j * 256 + xi[j]];

        for (int f = 0; f < K; f++) {
            float sum_v = 0.0f, sum_v_sq = 0.0f;
            for (int j = 0; j < d; j++) {
                float v = V[((long)j * 256 + xi[j]) * K + f];
                sum_v += v;
                sum_v_sq += v * v;
            }
            score += 0.5f * (sum_v * sum_v - sum_v_sq);
        }

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```