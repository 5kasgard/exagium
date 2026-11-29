```hypothesis
Family: label-fm (Factorization Machine). The Adult task has 14 features (mix of ordinal/categorical) where pairwise interactions matter (e.g., education × occupation, marital-status × relationship). A factorization machine models all pairwise interactions via low-rank embeddings (K=8 per feature value per class), capturing non-linearities missed by label-linear while staying extremely fast at inference (O(d·K·C) ≈ 14·8·2 ops). It should beat label-linear's 0.8524, targeting ≥0.860 accuracy at ~1200 Ir/item (between label-linear and label-mlp16). If dev accuracy ≤0.853, the interaction modeling adds no value here.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, numpy only.
Exports: magic 0x464D31, d, K, C; float32 W_lin[d][256][C], V[d][256][K][C], bias[C]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 600000, 50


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
    d, C = X.shape[1], card["classes"]
    rng = np.random.default_rng(SEED)

    # Parameters: W_lin[d,256,C], V[d,256,K,C], bias[C]
    W_lin = (rng.uniform(-0.01, 0.01, (d, 256, C)) * math.sqrt(6.0 / (256 * C))).astype(np.float32)
    V = (rng.uniform(-0.01, 0.01, (d, 256, K, C)) * math.sqrt(6.0 / (256 * K * C))).astype(np.float32)
    bias = np.zeros(C, np.float32)
    params = [W_lin, V, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_steps = min(MAX_EPOCHS * steps_per_epoch, math.ceil(SAMPLES / BATCH))
    t = 0

    for _ in range(max_steps):
        idx = rng.choice(n, BATCH, replace=False)
        xb, yb = X[idx], y[idx]  # (B, d), (B,)

        # Linear part: sum_j W_lin[j, xb[:,j], :] -> (B, C)
        lin = bias.copy()
        for j in range(d):
            lin += W_lin[j, xb[:, j], :]

        # FM part: 0.5 * sum_k ( (sum_j V[j, x_j, k, c])^2 - sum_j V[j, x_j, k, c]^2 )
        # V_gather: (B, d, K, C)
        V_gather = np.stack([V[j, xb[:, j], :, :] for j in range(d)], axis=1)
        V_sum = V_gather.sum(axis=1)                 # (B, K, C)
        V_sq_sum = (V_gather ** 2).sum(axis=1)       # (B, K, C)
        fm = 0.5 * ((V_sum ** 2 - V_sq_sum).sum(axis=1))  # (B, C)

        scores = lin + fm                            # (B, C)
        # Softmax + cross-entropy gradient
        scores -= scores.max(axis=1, keepdims=True)
        exp_scores = np.exp(scores)
        probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
        probs[np.arange(BATCH), yb] -= 1.0
        grad_scores = (probs / BATCH).astype(np.float32)  # (B, C)

        # Gradients
        g_bias = grad_scores.sum(axis=0)             # (C,)
        g_W_lin = np.zeros_like(W_lin)
        g_V = np.zeros_like(V)

        for j in range(d):
            xj = xb[:, j]
            # dL/dW_lin[j, xj, c] += grad_scores[b, c]
            np.add.at(g_W_lin[j], xj, grad_scores)

            # dL/dV[j, xj, k, c] += grad_scores[b, c] * (V_sum[b, k, c] - V[j, xj, k, c])
            V_sum_j = V_sum  # (B, K, C)
            V_j = V[j, xj, :, :]  # (B, K, C)
            diff = V_sum_j - V_j  # (B, K, C)
            grad_V_j = grad_scores[:, None, :] * diff  # (B, K, C)
            np.add.at(g_V[j], xj, grad_V_j)

        # L2 regularization
        g_W_lin += L2 * W_lin
        g_V += L2 * V
        g_bias += L2 * bias

        grads = [g_W_lin, g_V, g_bias]
        t += 1
        for i, (p, gr) in enumerate(zip(params, grads)):
            m, v = state[i]
            m *= 0.9; m += 0.1 * gr
            v *= 0.999; v += 0.001 * gr * gr
            m_hat = m / (1 - 0.9 ** t)
            v_hat = v / (1 - 0.999 ** t)
            p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Export
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class index (argmax).
 * Weights: magic 0x464D31, int32 d, K, C; float32 W_lin[d][256][C], V[d][256][K][C], bias[C]. */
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
    if (nw < 16 || hd[0] != 0x464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256) { fprintf(stderr, "bad C\n"); return 3; }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    const float *W_lin = p; p += (long)d * 256 * C;
    const float *V = p; p += (long)d * 256 * K * C;
    const float *bias = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *V_sum = malloc(sizeof(float) * K * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Linear part
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            const float *w = W_lin + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) scores[c] += w[c];
        }

        // FM part: V_sum[k,c] = sum_j V[j, xi[j], k, c]
        memset(V_sum, 0, sizeof(float) * K * C);
        for (int j = 0; j < d; j++) {
            const float *v = V + ((long)j * 256 + xi[j]) * K * C;
            for (int kk = 0; kk < K; kk++) {
                for (int c = 0; c < C; c++) {
                    V_sum[kk * C + c] += v[kk * C + c];
                }
            }
        }
        for (int kk = 0; kk < K; kk++) {
            for (int c = 0; c < C; c++) {
                float s = V_sum[kk * C + c];
                // subtract sum of squares
                float sq_sum = 0.0f;
                for (int j = 0; j < d; j++) {
                    const float *v = V + ((long)j * 256 + xi[j]) * K * C;
                    float vjk = v[kk * C + c];
                    sq_sum += vjk * vjk;
                }
                scores[c] += 0.5f * (s * s - sq_sum);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```