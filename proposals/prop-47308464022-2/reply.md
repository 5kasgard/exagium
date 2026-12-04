```hypothesis
Factorization Machines (FM) model pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where feature combinations (e.g., education×occupation) strongly predict income. With a small factor dimension (K=16), FM adds only ~115k parameters over the linear baseline, keeping inference fast (≈14×K multiply-adds per item). We expect dev accuracy >0.8524 (label-linear) at similar CPU cost. If dev accuracy ≤0.8524, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy only.
Exports: magic 0x464D31, d, K, C; float32 bias, w[d*256], V[d*256*K] (row-major)."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 16                  # factor dimension
LR = 0.01
L2 = 1e-4
BATCH = 64
SAMPLES = 600000
MAX_EPOCHS = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def sigmoid(x):
    return 1.0 / (1.0 + np.exp(-x))

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]          # 14
    C = card["classes"]                 # 2
    F = d * 256                         # 3584 feature slots (col*256 + val)

    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n = X_bytes.shape[0]

    # feature indices for each example: (n, d)
    feat_idx = (np.arange(d, dtype=np.int32) * 256 + X_bytes).astype(np.int32)

    rng = np.random.default_rng(SEED)
    # parameters
    bias = np.float32(0.0)
    w = rng.normal(0, 0.01, F).astype(np.float32)
    V = rng.normal(0, 0.01, (F, K)).astype(np.float32)

    # Adam state
    m_bias = v_bias = np.float32(0.0)
    m_w = np.zeros_like(w); v_w = np.zeros_like(w)
    m_V = np.zeros_like(V); v_V = np.zeros_like(V)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            idx_feat = feat_idx[idx]            # (B, d)
            yy = y[idx]                         # (B,)
            B = len(idx)

            # ---- forward ----
            # linear part: sum_j w[feat_idx]
            lin = np.sum(w[idx_feat], axis=1)   # (B,)
            # factor part: 0.5 * sum_k [ (sum_j V_ij,k)^2 - sum_j V_ij,k^2 ]
            V_act = V[idx_feat]                 # (B, d, K)
            sum_V = np.sum(V_act, axis=1)       # (B, K)
            sum_sq_V = np.sum(V_act * V_act, axis=1)  # (B, K)
            factor = 0.5 * np.sum(sum_V * sum_V - sum_sq_V, axis=1)  # (B,)
            score = bias + lin + factor         # (B,)
            p = sigmoid(score)                  # (B,)

            # ---- backward ----
            grad_score = (p - yy).astype(np.float32)   # (B,)

            # bias
            g_bias = np.sum(grad_score)
            # linear weights
            g_w = np.zeros_like(w)
            np.add.at(g_w, idx_feat.ravel(), np.repeat(grad_score, d))
            # V
            g_V = np.zeros_like(V)
            # For each factor k: dL/dV_ij,k = grad_score_i * (sum_V_i,k - V_ij,k)
            # We can vectorize over k by broadcasting
            # sum_V shape (B,K), V_act shape (B,d,K), grad_score (B,)
            # diff = sum_V[:, None, :] - V_act   -> (B, d, K)
            diff = sum_V[:, None, :] - V_act
            grad_V = grad_score[:, None, None] * diff   # (B, d, K)
            np.add.at(g_V, idx_feat.ravel(), grad_V.reshape(-1, K))

            # L2 regularization
            g_w += L2 * w
            g_V += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * g_bias
            v_bias = beta2 * v_bias + (1 - beta2) * g_bias * g_bias
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # w
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_hat_w = m_w / (1 - beta1 ** t)
            v_hat_w = v_w / (1 - beta2 ** t)
            w -= LR * m_hat_w / (np.sqrt(v_hat_w) + eps)

            # V
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V
            m_hat_V = m_V / (1 - beta1 ** t)
            v_hat_V = v_V / (1 - beta2 ** t)
            V -= LR * m_hat_V / (np.sqrt(v_hat_V) + eps)

    # ---- export ----
    # magic, d, K, C
    out = struct.pack("<4i", 0x464D31, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += w.astype("<f4").tobytes()
    out += V.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0 or 1). */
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
    if (C != 2 || d != 14 || K < 1 || K > 256) { fprintf(stderr, "bad header\n"); return 3; }
    int F = d * 256;
    long expected = 16 + 4L + 4L * F + 4L * F * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *w = bias + 1;
    const float *V = w + F;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        float sum_V[256];       // K <= 256
        float sum_sq_V[256];
        for (int kk = 0; kk < K; kk++) { sum_V[kk] = 0.0f; sum_sq_V[kk] = 0.0f; }

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            lin += w[idx];
            const float *v = V + (long)idx * K;
            for (int kk = 0; kk < K; kk++) {
                float val = v[kk];
                sum_V[kk] += val;
                sum_sq_V[kk] += val * val;
            }
        }

        float factor = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            float s = sum_V[kk];
            factor += 0.5f * (s * s - sum_sq_V[kk]);
        }

        float score = *bias + lin + factor;
        float p = 1.0f / (1.0f + expf(-score));
        unsigned char best = (p > 0.5f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```