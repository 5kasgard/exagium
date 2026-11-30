```hypothesis
Family: label-fm (Factorization Machine with per-class latent vectors).
Why: Adult has 14 mixed-type features; pairwise interactions (e.g., education × occupation) are known to boost accuracy. A low-rank FM (K=8) adds only ~64k parameters, fits in cache, and computes interactions in O(d·K) per record. Shared linear weights + class-specific latent vectors give expressive interactions without blowing up inference cost. If dev accuracy ≤ label-linear (0.8524) or Ir/item > 1000, the family does not justify its complexity.
```

```python
"""label-fm: Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic 0x464D4C31, int32 d, K, C; float32 bias[C];
for each of d columns: linear_weight[256][C], latent_vector[256][C][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100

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

    # parameters
    bias = np.zeros(C, np.float32)
    W = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    V = (rng.normal(0, 0.01, (d, 256, C, K))).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.zeros_like(bias), np.zeros_like(bias)
    m_W, v_W = np.zeros_like(W), np.zeros_like(W)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)

    n = X.shape[0]
    steps_per_epoch = (n + BATCH - 1) // BATCH
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            B = len(yb)

            # fetch embeddings
            W_b = W[:, xb.T, :].transpose(1, 0, 2)          # (B, d, C)
            V_b = V[:, xb.T, :, :].transpose(1, 0, 2, 3)    # (B, d, C, K)

            # linear term
            lin = W_b.sum(axis=1)                           # (B, C)

            # interaction term
            S = V_b.sum(axis=1)                             # (B, C, K)
            S2 = (V_b * V_b).sum(axis=1)                    # (B, C, K)
            inter = 0.5 * ((S * S - S2).sum(axis=2))        # (B, C)

            scores = bias + lin + inter                     # (B, C)

            # softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            grad_scores = probs / B                         # (B, C)

            # gradients
            g_bias = grad_scores.sum(axis=0)                # (C,)
            g_W = np.zeros_like(W)
            g_V = np.zeros_like(V)

            # linear weight gradient: for each sample, feature j, class c
            # vectorized scatter-add
            for j in range(d):
                idx_j = xb[:, j]                            # (B,)
                g_W[j, idx_j] += grad_scores                # (B, C) added to (256, C)

            # latent vector gradient
            # d(inter)/dV_{j,c,k} = (S_{c,k} - V_{j,c,k}) * grad_scores_c
            for j in range(d):
                idx_j = xb[:, j]                            # (B,)
                V_j = V_b[:, j, :, :]                       # (B, C, K)
                S_j = S - V_j                               # (B, C, K)
                g_V_j = S_j * grad_scores[:, :, None]       # (B, C, K)
                for c in range(C):
                    g_V[j, idx_j, c] += g_V_j[:, c, :]      # (B, K) -> (256, K)

            # L2 regularization
            g_bias += L2 * bias
            g_W += L2 * W
            g_V += L2 * V

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # W
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * g_W * g_W
            m_hat = m_W / (1 - beta1 ** t)
            v_hat = v_W / (1 - beta2 ** t)
            W -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat = m_V / (1 - beta1 ** t)
            v_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # write weights
    magic = 0x464D4C31
    out = struct.pack("<4i", magic, d, K, C)
    out += bias.astype("<f4").tobytes()
    for j in range(d):
        out += W[j].astype("<f4").tobytes()
        out += V[j].astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-fm inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class index (0 or 1).
 * Weights format: magic 0x464D4C31, int32 d, K, C; float32 bias[C];
 * for each column: linear_weight[256][C], latent_vector[256][C][K]. */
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || K <= 0 || d <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + (size_t)C * 4 + (size_t)d * (256 * C * 4 + 256 * C * K * 4);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *W = bias + C;
    const float *V = W + (long)d * 256 * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *S = malloc((size_t)C * K * sizeof(float));
    float *S2 = malloc((size_t)C * K * sizeof(float));
    float *scores = malloc((size_t)C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int c = 0; c < C; c++)
            for (int kk = 0; kk < K; kk++)
                S[c * K + kk] = S2[c * K + kk] = 0.0f;

        for (int j = 0; j < d; j++) {
            unsigned char idx = xi[j];
            const float *Wj = W + ((long)j * 256 + idx) * C;
            const float *Vj = V + ((long)j * 256 + idx) * C * K;
            for (int c = 0; c < C; c++) {
                scores[c] += Wj[c];
                for (int kk = 0; kk < K; kk++) {
                    float v = Vj[c * K + kk];
                    S[c * K + kk] += v;
                    S2[c * K + kk] += v * v;
                }
            }
        }

        for (int c = 0; c < C; c++) {
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) {
                float s = S[c * K + kk];
                inter += 0.5f * (s * s - S2[c * K + kk]);
            }
            scores[c] += inter;
        }

        unsigned char best = scores[1] > scores[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }

    free(S); free(S2); free(scores);
    return 0;
}
```