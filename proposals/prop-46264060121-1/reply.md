```hypothesis
Factorization machines model pairwise feature interactions via low-rank latent vectors, capturing pixel correlations in optdigits that a linear model misses. With k=4 the parameter count stays small (~3.2 MB) and inference cost is O(d*k*C) ≈ 2560 multiply-adds per item. If dev accuracy does not exceed label-linear's 0.9613, either interactions are not predictive here or the rank is too low.
```
```python
"""Factorization Machine family for label tasks with fixed-size byte items (ordinal features).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports per-byte lookup tables for linear weights and latent vectors (k=4).
Weights format: int32 magic 0x464D4C31, d, C, k; float32 linear[d][256][C], latent[d][256][k][C], w0[C]."""
import json, math, struct, sys

import numpy as np

K = 4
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
    rng = np.random.default_rng(SEED)

    # ordinal z-score statistics
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)  # (n, d)

    # parameters
    w0 = np.zeros(C, np.float32)
    W = np.zeros((d, C), np.float32)
    V = (rng.normal(0, 0.01, (d, K, C)) * math.sqrt(2.0 / d)).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.zeros_like(w0), np.zeros_like(w0)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0
    n = Xn.shape[0]
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            x = Xn[idx]          # (b, d)
            yy = y[idx]          # (b,)
            b = x.shape[0]

            # forward
            linear = x @ W + w0                          # (b, C)
            s_v = np.einsum('bi,ijk->bjk', x, V)         # (b, K, C)
            s_v2 = np.einsum('bi,ijk->bjk', x * x, V * V)  # (b, K, C)
            inter = 0.5 * np.sum(s_v * s_v - s_v2, axis=1)  # (b, C)
            logits = linear + inter                       # (b, C)

            # softmax + cross-entropy gradient
            logits -= logits.max(axis=1, keepdims=True)
            exp_logits = np.exp(logits)
            probs = exp_logits / exp_logits.sum(axis=1, keepdims=True)
            probs[np.arange(b), yy] -= 1.0
            grad_logits = probs / b                        # (b, C)

            # gradients
            g_w0 = grad_logits.sum(axis=0)                 # (C,)
            g_W = x.T @ grad_logits + L2 * W               # (d, C)

            # dL/dV_{i,u,c} = sum_b x_{b,i} * (s_v_{b,u,c} - V_{i,u,c} * x_{b,i}) * grad_logits_{b,c}
            # compute efficiently:
            # term1 = x.T @ (s_v * grad_logits[:, None, :])  -> (d, K, C)
            # term2 = V * (x.T @ (x * grad_logits[:, None, :]))? Let's derive:
            # sum_b x_{b,i} * V_{i,u,c} * x_{b,i} * grad_logits_{b,c} = V_{i,u,c} * sum_b x_{b,i}^2 * grad_logits_{b,c}
            # So we need sum_b x_{b,i}^2 * grad_logits_{b,c} per (i,c)
            x2 = x * x
            g_V = np.einsum('bi,buk->iuk', x, s_v * grad_logits[:, None, :]) \
                - V * np.einsum('bi,bc->ic', x2, grad_logits)[:, None, :] \
                + L2 * V

            t += 1
            # Adam updates
            for param, grad, m, v in [(w0, g_w0, m_w0, v_w0),
                                      (W, g_W, m_W, v_W),
                                      (V, g_V, m_V, v_V)]:
                m *= 0.9; m += 0.1 * grad
                v *= 0.999; v += 0.001 * grad * grad
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Build lookup tables for inference: for each feature i and byte value v (0..255)
    # linear_table[i, v, c] = W[i, c] * (v - mu[i]) / sd[i]
    # latent_table[i, v, u, c] = V[i, u, c] * (v - mu[i]) / sd[i]
    vals = np.arange(256, dtype=np.float32)
    scaled = (vals[:, None] - mu[None, :]) / sd[None, :]   # (256, d)
    # We need (d, 256, C) and (d, 256, K, C)
    linear_table = np.zeros((d, 256, C), np.float32)
    latent_table = np.zeros((d, 256, K, C), np.float32)
    for i in range(d):
        linear_table[i] = scaled[:, i:i+1] * W[i:i+1, :]   # (256, C)
        latent_table[i] = scaled[:, i:i+1, None] * V[i:i+1, :, :]  # (256, K, C)

    # Write weights.bin
    magic = 0x464D4C31  # 'FML1'
    header = struct.pack("<4i", magic, d, C, K)
    out = header
    out += linear_table.astype("<f4").tobytes()
    out += latent_table.astype("<f4").tobytes()
    out += w0.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class index (argmax).
 * Weights format: int32 magic 0x464D4C31, d, C, k; float32 linear[d][256][C], latent[d][256][k][C], w0[C]. */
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
    if (nw < 16 || hd[0] != 0x464D4C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *latent = linear + (long)d * 256 * C;
    const float *w0 = latent + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * C * K);
    float *sum_v2 = malloc(sizeof(float) * C * K);
    float *logits = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // initialize
        for (int c = 0; c < C; c++) {
            logits[c] = w0[c];
            for (int u = 0; u < K; u++) {
                sum_v[c * K + u] = 0.0f;
                sum_v2[c * K + u] = 0.0f;
            }
        }

        // accumulate linear and latent sums
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_ptr = linear + ((long)j * 256 + v) * C;
            const float *lat_ptr = latent + ((long)j * 256 + v) * K * C;
            for (int c = 0; c < C; c++) {
                logits[c] += lin_ptr[c];
                for (int u = 0; u < K; u++) {
                    float val = lat_ptr[u * C + c];
                    sum_v[c * K + u] += val;
                    sum_v2[c * K + u] += val * val;
                }
            }
        }

        // add interaction term
        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int u = 0; u < K; u++) {
                float sv = sum_v[c * K + u];
                inter += sv * sv - sum_v2[c * K + u];
            }
            logits[c] += 0.5f * inter;
        }

        // argmax
        unsigned char best = 0;
        for (int c = 1; c < C; c++)
            if (logits[c] > logits[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```