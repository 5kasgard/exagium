```hypothesis
label-fm: Factorization Machine with embedding size 4, capturing pairwise feature interactions via dot products of per-feature-value embeddings. It should beat label-linear on Adult because income prediction relies on interactions (e.g., education × occupation) that a linear model misses, while FM models them with O(d·k) parameters. It will fail if the optimal embedding size is larger than 4 or if higher-order interactions dominate, causing underfitting.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. FM with k=4 embeddings, Adam lr=1e-3, L2=1e-4, batch=64,
epochs=min(50, ceil(600000/n)). Weights: magic, d, k, w0, w_flat[d*256], V_flat[d*256*k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-3, 1e-4, 64, 600000, 50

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
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    w0 = np.float32(0.0)
    w = np.zeros(d * 256, dtype=np.float32)
    V = (rng.normal(0, 0.01, size=(d * 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_V, v_V = np.zeros_like(V), np.zeros_like(V)
    t = 0

    # Precompute flat indices for each feature
    offsets = np.arange(d) * 256
    flat_idx = X + offsets  # (n, d)

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = flat_idx[idx]          # (B, d)
            yb = y[idx]                 # (B,)
            B = len(yb)

            # Gather parameters
            w_b = w[xb]                 # (B, d)
            V_b = V[xb]                 # (B, d, K)

            # Forward
            linear = w0 + w_b.sum(axis=1)                     # (B,)
            emb_sum = V_b.sum(axis=1)                         # (B, K)
            emb_sq_sum = (V_b * V_b).sum(axis=1)              # (B, K)
            interaction = 0.5 * ((emb_sum * emb_sum - emb_sq_sum).sum(axis=1))
            score = linear + interaction                      # (B,)

            # Logistic loss gradient
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)                # (B,)

            # Gradients
            g_w0 = grad.mean()
            g_w_b = grad[:, None]                             # (B, 1)
            g_V_b = grad[:, None, None] * (emb_sum[:, None, :] - V_b)  # (B, d, K)

            # Scatter-add to parameter gradients
            g_w = np.zeros_like(w)
            g_V = np.zeros_like(V)
            np.add.at(g_w, xb.ravel(), g_w_b.ravel())
            np.add.at(g_V, xb.ravel(), g_V_b.reshape(-1, K))
            g_w /= B
            g_V /= B
            g_w += L2 * w
            g_V += L2 * V

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            m_w0 = beta1 * m_w0 + (1 - beta1) * g_w0
            v_w0 = beta2 * v_w0 + (1 - beta2) * g_w0 * g_w0
            m_w = beta1 * m_w + (1 - beta1) * g_w
            v_w = beta2 * v_w + (1 - beta2) * g_w * g_w
            m_V = beta1 * m_V + (1 - beta1) * g_V
            v_V = beta2 * v_V + (1 - beta2) * g_V * g_V

            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            m_w_hat = m_w / (1 - beta1 ** t)
            v_w_hat = v_w / (1 - beta2 ** t)
            m_V_hat = m_V / (1 - beta1 ** t)
            v_V_hat = v_V / (1 - beta2 ** t)

            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)
            w -= LR * m_w_hat / (np.sqrt(v_w_hat) + eps)
            V -= LR * m_V_hat / (np.sqrt(v_V_hat) + eps)

    # Write weights
    magic = 0x464D3131  # 'FM11'
    out = struct.pack("<Iii", magic, d, K)
    out += struct.pack("<f", w0)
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
    if (nw < 12 || hd[0] != 0x464D3131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2];
    if (d != 14 || K != 4) { fprintf(stderr, "unexpected d=%d K=%d\n", d, K); return 3; }
    size_t expected = 12 + 4 + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 3);
    float w0 = p[0];
    const float *w = p + 1;
    const float *V = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *emb_sum = (float *)calloc(K, sizeof(float));
    float *emb_sq_sum = (float *)calloc(K, sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float score = w0;
        memset(emb_sum, 0, K * sizeof(float));
        memset(emb_sq_sum, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            int idx = j * 256 + xi[j];
            score += w[idx];
            const float *v = V + (long)idx * K;
            for (int u = 0; u < K; u++) {
                float val = v[u];
                emb_sum[u] += val;
                emb_sq_sum[u] += val * val;
            }
        }
        float inter = 0.0f;
        for (int u = 0; u < K; u++) {
            inter += emb_sum[u] * emb_sum[u] - emb_sq_sum[u];
        }
        score += 0.5f * inter;

        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```