```hypothesis
Family: label-fm (factorization machine with shared embeddings). 
Why: Adult has mixed ordinal/categorical features; pairwise interactions (e.g., education × occupation) are known to help. A rank-8 FM adds only ~28k embedding parameters (14 fields × 256 values × 8) and computes interactions in O(d·k) per record, keeping inference fast. 
Failure signal: dev accuracy ≤ 0.8524 (linear) or Ir/item > 2000 (mlp16 territory).
```

```python
"""Factorization Machine for tabular label tasks (fixed-size byte items).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: magic 0x464D4C31, d, k, C; float32 linear[C][d][256], embed[d][256][k], bias[C]."""
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen on tuning split, then trained on all train)
K = 8                # embedding rank
SEED = 1
LR = 0.01
L2 = 1e-4
BATCH = 64
MAX_EPOCHS = 100
SAMPLES = 600000     # same as linear family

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
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Parameters
    W_lin = np.zeros((C, d, 256), dtype=np.float32)   # linear weights
    V = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)  # embeddings
    bias = np.zeros(C, dtype=np.float32)

    # Adam state
    m_W = np.zeros_like(W_lin); v_W = np.zeros_like(W_lin)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    m_b = np.zeros_like(bias); v_b = np.zeros_like(bias)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            # Linear part: for each class, sum over fields
            lin = bias.reshape(1, C).repeat(B, axis=0)  # (B, C)
            for j in range(d):
                vals = xb[:, j]  # (B,)
                for c in range(C):
                    lin[:, c] += W_lin[c, j, vals]

            # Embedding part: sum_emb and sum_emb_sq over fields
            sum_emb = np.zeros((B, K), dtype=np.float32)
            sum_emb_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                vals = xb[:, j]
                Vj = V[j, vals]          # (B, K)
                sum_emb += Vj
                sum_emb_sq += Vj * Vj

            interaction = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1, keepdims=True)  # (B, 1)
            logits = lin + interaction  # (B, C)

            # Softmax cross-entropy
            logits_max = np.max(logits, axis=1, keepdims=True)
            exp_logits = np.exp(logits - logits_max)
            probs = exp_logits / np.sum(exp_logits, axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dlogits = probs / B  # (B, C)

            # Gradients
            # bias
            g_bias = np.sum(dlogits, axis=0)  # (C,)

            # linear weights
            g_W = np.zeros_like(W_lin)
            for j in range(d):
                vals = xb[:, j]
                for c in range(C):
                    np.add.at(g_W[c, j], vals, dlogits[:, c])

            # embeddings
            # d_interaction/dV_jiu = (sum_emb_u - V_jiu) * (dlogits_sum)
            dlogits_sum = np.sum(dlogits, axis=1)  # (B,)
            g_V = np.zeros_like(V)
            for j in range(d):
                vals = xb[:, j]
                Vj = V[j, vals]  # (B, K)
                # For each example, each u: grad = dlogits_sum[i] * (sum_emb[i,u] - Vj[i,u])
                grad_Vj = dlogits_sum[:, None] * (sum_emb - Vj)
                # Accumulate into g_V[j, vals]
                for u in range(K):
                    np.add.at(g_V[j, :, u], vals, grad_Vj[:, u])

            # L2 regularization
            g_W += L2 * W_lin
            g_V += L2 * V

            # Adam update
            t += 1
            # bias
            m_b = beta1 * m_b + (1 - beta1) * g_bias
            v_b = beta2 * v_b + (1 - beta2) * (g_bias * g_bias)
            m_b_hat = m_b / (1 - beta1 ** t)
            v_b_hat = v_b / (1 - beta2 ** t)
            bias -= LR * m_b_hat / (np.sqrt(v_b_hat) + eps)

            # W_lin
            m_W = beta1 * m_W + (1 - beta1) * g_W
            v_W = beta2 * v_W + (1 - beta2) * (g_W * g_W)
            m_W_hat = m_W / (1 - beta1 ** t)
            v_W_hat = v_W / (1 - beta2 ** t)
            W_lin -= LR * m_W_hat / (np.sqrt(v_W_hat) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * (g_V * g_V)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights.bin
    # Layout: magic, d, K, C; then linear (C*d*256), embed (d*256*K), bias (C)
    magic = 0x464D4C31  # 'FML1'
    expected_size = 16 + 4 * (C * d * 256 + d * 256 * K + C)
    out = struct.pack("<4i", magic, d, K, C)
    out += W_lin.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    if len(out) != expected_size:
        sys.stderr.write(f"weight size mismatch: {len(out)} vs {expected_size}\n")
        sys.exit(1)
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (d=14). Output: one byte class index (0 or 1). */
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
    if (C != 2 || d != 14 || K <= 0 || K > 64) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16L + 4L * ((long)C * d * 256 + (long)d * 256 * K + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *embed = linear + (long)C * d * 256;
    const float *bias = embed + (long)d * 256 * K;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = calloc(K, sizeof(float));
    float *sum_emb_sq = calloc(K, sizeof(float));
    float scores[2];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // reset accumulators
        for (int u = 0; u < K; u++) { sum_emb[u] = 0.0f; sum_emb_sq[u] = 0.0f; }
        scores[0] = bias[0]; scores[1] = bias[1];

        // linear part
        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *lin_j = linear + j * 256;  // for class 0
            scores[0] += lin_j[v];
            scores[1] += lin_j[v + (long)d * 256];  // class 1 offset

            // embedding part
            const float *emb_j = embed + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float e = emb_j[u];
                sum_emb[u] += e;
                sum_emb_sq[u] += e * e;
            }
        }

        // interaction term (same for both classes)
        float interaction = 0.0f;
        for (int u = 0; u < K; u++) {
            float s = sum_emb[u];
            interaction += 0.5f * (s * s - sum_emb_sq[u]);
        }
        scores[0] += interaction;
        scores[1] += interaction;

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    free(sum_emb); free(sum_emb_sq);
    return 0;
}
```