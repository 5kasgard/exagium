```hypothesis
Factorization Machine (FM) with shared low-rank embeddings (K=8) and per-class interaction weights.
Captures pairwise feature interactions crucial for Adult (e.g., education × occupation) while keeping
inference O(d·K) ≈ 112 ops/item. Trained with Adam (lr=3e-3, L2=1e-4) on all 14 features as 256-way
categoricals. Expects to beat label-linear (0.8524) and approach label-mlp16 (0.8591) at lower CPU cost.
Failure if dev accuracy ≤0.8524 or CPU instructions/item >2× label-linear.
```

```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy. Each feature is a byte (0..255). Shared embeddings
dim K=8, per-class linear weights and interaction scalars. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Exports: magic 0x464D4C31, d, K, C; float32 V[d*256*K], W[d*256*C], b[C], w_inter[C]."""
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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # V: (d, 256, K) embeddings
    V = (rng.normal(0, 1, (d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)
    # W: (d, 256, C) linear weights
    W = np.zeros((d, 256, C), np.float32)
    b = np.zeros(C, np.float32)
    w_inter = np.zeros(C, np.float32)

    params = [V, W, b, w_inter]
    # Adam state: m, v for each param
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(idx)

            # Gather embeddings and linear weights
            # V_gather: (B, d, K)
            V_gather = V[np.arange(d), xb.T].transpose(1, 0, 2)
            # W_gather: (B, d, C)
            W_gather = W[np.arange(d), xb.T].transpose(1, 0, 2)

            # Linear part
            linear = b + np.sum(W_gather, axis=1)                 # (B, C)
            # Interaction part
            sum_v = np.sum(V_gather, axis=1)                      # (B, K)
            sum_v2 = np.sum(V_gather * V_gather, axis=1)          # (B, K)
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # (B,)

            scores = linear + w_inter * interaction[:, None]      # (B, C)

            # Softmax cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(B), yb] -= 1.0
            dscores = probs / B                                   # (B, C)

            # Gradients
            db = np.sum(dscores, axis=0)                          # (C,)
            dw_inter = np.sum(dscores * interaction[:, None], axis=0)  # (C,)

            # Linear weights gradient: each feature gets same dscores
            dW_gather = dscores[:, None, :]                       # (B, 1, C) -> broadcast to (B, d, C)

            # Embedding gradients
            d_inter = np.sum(dscores * w_inter, axis=1)           # (B,)
            ds = d_inter[:, None] * sum_v                         # (B, K)
            dV_gather = ds[:, None, :] - d_inter[:, None, None] * V_gather  # (B, d, K)

            # Accumulate into parameter gradients using np.add.at
            grad_V = np.zeros_like(V)
            grad_W = np.zeros_like(W)
            np.add.at(grad_V, (np.arange(d)[:, None], xb[idx].T, np.zeros(K, dtype=int)), dV_gather.transpose(1, 0, 2))
            np.add.at(grad_W, (np.arange(d)[:, None], xb[idx].T, np.zeros(C, dtype=int)), dW_gather.transpose(1, 0, 2))
            # The above add.at is not correctly broadcasting; we need a proper scatter.
            # Let's do a loop over features for clarity and correctness (d=14 small).
            grad_V = np.zeros_like(V)
            grad_W = np.zeros_like(W)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(grad_V[j], vals, dV_gather[:, j, :])
                np.add.at(grad_W[j], vals, dW_gather[:, j, :])

            # L2 regularization
            grad_V += L2 * V
            grad_W += L2 * W

            grads = [grad_V, grad_W, db, dw_inter]

            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                m_hat = m / (1 - 0.9 ** t)
                v_hat = v / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Write weights
    magic = 0x464D4C31  # 'FML1'
    out = struct.pack("<4i", magic, d, K, C)
    out += V.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    out += w_inter.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0 or 1).
 * Weights format: int32 magic(0x464D4C31), d, K, C; float32 V[d*256*K], W[d*256*C], b[C], w_inter[C]. */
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
    if (C != 2 || d != 14 || K != 8) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + 4L * ((long)d * 256 * K + (long)d * 256 * C + C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *V = (const float *)(hd + 4);
    const float *W = V + (long)d * 256 * K;
    const float *b = W + (long)d * 256 * C;
    const float *w_inter = b + C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float scores[2] = {b[0], b[1]};
        float sum_v[8] = {0};
        float sum_v2[8] = {0};

        for (int j = 0; j < d; j++) {
            int val = xi[j];
            const float *w = W + ((long)j * 256 + val) * C;
            scores[0] += w[0];
            scores[1] += w[1];
            const float *v = V + ((long)j * 256 + val) * K;
            for (int kk = 0; kk < K; kk++) {
                float vk = v[kk];
                sum_v[kk] += vk;
                sum_v2[kk] += vk * vk;
            }
        }

        float interaction = 0.0f;
        for (int kk = 0; kk < K; kk++) {
            interaction += sum_v[kk] * sum_v[kk] - sum_v2[kk];
        }
        interaction *= 0.5f;
        scores[0] += w_inter[0] * interaction;
        scores[1] += w_inter[1] * interaction;

        unsigned char best = (scores[1] > scores[0]) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```