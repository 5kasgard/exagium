```hypothesis
Factorization Machine (FM) with rank-4 latent vectors, treating each of the 14 pre-binned features as categorical (256 values). FM captures pairwise interactions crucial for Adult (e.g., education×occupation) with only ~18K parameters. Trained with Adam (lr=0.01, L2=1e-4, batch=256) for min(100, ceil(600000/n)) epochs. Inference computes a single score in O(d·k) ~ 56 FLOPs/item. Expected dev accuracy >0.8524 (label-linear) with Ir/item < 2000 (well below label-gbdt's 7570). Failure if dev accuracy ≤0.8524 or Ir/item > 2000.
```

```python
"""Factorization Machine (rank-4) for tabular label tasks with byte features.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format: magic 0x324C4D46 ("FML2"), int32 d, k, C (C=1), then float32 bias, linear[d,256], latent[d,256,k]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K = 4
LR = 0.01
L2 = 1e-4
BATCH = 256
SAMPLES = 600000
MAX_EPOCHS = 100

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
    assert C == 2, "This FM expects binary classification (C=2), but we treat as single-output."
    # Load data
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters (float32)
    bias = np.array([0.0], dtype=np.float32)
    linear = np.zeros((d, 256), dtype=np.float32)
    latent = (rng.normal(0, 0.01, (d, 256, K)) * math.sqrt(2.0 / K)).astype(np.float32)

    params = [bias, linear, latent]
    # Adam state
    m = [np.zeros_like(p) for p in params]
    v = [np.zeros_like(p) for p in params]
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward
            # linear term
            lin = bias[0] + np.sum(linear[np.arange(d), xb.T], axis=0)  # (b,)
            # interaction term
            # gather latent vectors: (d, b, K)
            lv = latent[np.arange(d)[:, None], xb.T]   # (d, b, K)
            sum_v = np.sum(lv, axis=0)                 # (b, K)
            sum_v_sq = np.sum(lv * lv, axis=0)         # (b, K)
            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)  # (b,)
            score = lin + inter
            p = 1.0 / (1.0 + np.exp(-score))
            # Loss gradient (binary cross-entropy)
            d_score = (p - yb).astype(np.float32)      # (b,)

            # Gradients
            g_bias = np.array([d_score.sum()], dtype=np.float32)
            g_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_linear[j], xb[:, j], d_score)
            g_latent = np.zeros_like(latent)
            for j in range(d):
                v_j = lv[j]                     # (b, K)
                # d_inter/d_v_j = sum_v - v_j
                grad_v = d_score[:, None] * (sum_v - v_j)   # (b, K)
                for u in range(K):
                    np.add.at(g_latent[j, :, u], xb[:, j], grad_v[:, u])

            # L2 regularization
            g_linear += L2 * linear
            g_latent += L2 * latent

            # Adam update
            t += 1
            grads = [g_bias, g_linear, g_latent]
            for i, (p, gr) in enumerate(zip(params, grads)):
                m[i] = beta1 * m[i] + (1 - beta1) * gr
                v[i] = beta2 * v[i] + (1 - beta2) * (gr * gr)
                m_hat = m[i] / (1 - beta1 ** t)
                v_hat = v[i] / (1 - beta2 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Save weights
    # magic "FML2" = 0x324C4D46 little-endian
    out = struct.pack("<4i", 0x324C4D46, d, K, 1)
    out += bias.astype("<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += latent.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Each input record = d bytes (d=14). Output record = 1 byte (0 or 1).
 * Weights format: int32 magic=0x324C4D46, d, k, C(=1); float32 bias, linear[d*256], latent[d*256*k]. */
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
    if (nw < 16 || hd[0] != 0x324C4D46) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1) { fprintf(stderr, "expected C=1\n"); return 3; }
    long expected = 16L + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }

    const float *bias = (const float *)(hd + 4);
    const float *linear = bias + 1;
    const float *latent = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out_byte = 0;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = bias[0];
        // linear term
        for (int j = 0; j < d; j++) {
            score += linear[(long)j * 256 + xi[j]];
        }
        // interaction term
        float sum_v[8];  // K <= 8 (we use 4)
        float sum_v_sq[8];
        for (int u = 0; u < K; u++) { sum_v[u] = 0.0f; sum_v_sq[u] = 0.0f; }
        for (int j = 0; j < d; j++) {
            const float *v = latent + ((long)j * 256 + xi[j]) * K;
            for (int u = 0; u < K; u++) {
                float val = v[u];
                sum_v[u] += val;
                sum_v_sq[u] += val * val;
            }
        }
        for (int u = 0; u < K; u++) {
            score += 0.5f * (sum_v[u] * sum_v[u] - sum_v_sq[u]);
        }
        out_byte = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &out_byte, 1);
    }
    return 0;
}
```