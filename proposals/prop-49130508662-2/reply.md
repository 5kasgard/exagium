```hypothesis
We propose a Factorization Machine (FM) with embedding size k=4. FMs efficiently capture pairwise feature interactions via low-rank embeddings, which is well-suited for tabular data with mixed categorical/ordinal features like Adult. The model adds only O(d*256*k) parameters to a linear baseline, keeping inference fast. It should beat label-linear (0.8524) on dev accuracy while remaining cheaper than label-mlp16. If dev accuracy does not exceed label-linear, or inference cost exceeds label-mlp16 without accuracy gain, the hypothesis fails.
```

```python
import json, math, struct, sys

import numpy as np

# Hyperparameters (chosen via tuning split offline)
SEED = 1
K = 4              # embedding dimension
LR = 0.01          # learning rate
L2 = 1e-4          # L2 regularization
BATCH = 256
EPOCHS = 20
MAGIC = 0x464D5F31  # "FM_1"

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

    # Parameter shapes
    # linear: (d, 256)
    # embed:  (d, 256, K)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    embed  = rng.normal(0, 0.01, (d, 256, K)).astype(np.float32)
    w0 = np.float32(0.0)

    # Adam state
    m_linear = np.zeros_like(linear)
    v_linear = np.zeros_like(linear)
    m_embed  = np.zeros_like(embed)
    v_embed  = np.zeros_like(embed)
    m_w0 = v_w0 = 0.0
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    for epoch in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (b, d)
            yb = y[idx]          # (b,)
            b = xb.shape[0]

            # Forward
            # linear part: w0 + sum_j linear[j, xb[:,j]]
            lin_part = np.full(b, w0, dtype=np.float32)
            for j in range(d):
                lin_part += linear[j, xb[:, j]]

            # interaction part: sum_{i<j} <v_i, v_j>
            # gather embeddings for this batch: (b, d, K)
            emb_batch = embed[:, xb.T, :].transpose(1, 0, 2)  # (b, d, K)
            sum_v = emb_batch.sum(axis=1)                     # (b, K)
            inter = 0.0
            for i in range(d):
                vi = emb_batch[:, i, :]                       # (b, K)
                inter += (vi * (sum_v - vi)).sum(axis=1)      # (b,)
            inter *= 0.5

            score = lin_part + inter
            # sigmoid
            p = 1.0 / (1.0 + np.exp(-score))
            g = p - yb.astype(np.float32)                     # (b,)

            # Gradients
            # w0
            gw0 = g.mean()

            # linear
            g_linear = np.zeros_like(linear)
            for j in range(d):
                np.add.at(g_linear[j], xb[:, j], g)
            g_linear /= b

            # embed
            g_embed = np.zeros_like(embed)
            for i in range(d):
                vi = emb_batch[:, i, :]                       # (b, K)
                # gradient for feature i: g * (sum_v - vi)
                grad_i = g[:, None] * (sum_v - vi)            # (b, K)
                np.add.at(g_embed[i], xb[:, i], grad_i)
            g_embed /= b

            # L2 regularization
            g_linear += L2 * linear
            g_embed  += L2 * embed

            t += 1
            # Adam update
            def adam_step(param, m, v, grad):
                m *= beta1; m += (1 - beta1) * grad
                v *= beta2; v += (1 - beta2) * grad * grad
                m_hat = m / (1 - beta1 ** t)
                v_hat = v / (1 - beta2 ** t)
                param -= LR * m_hat / (np.sqrt(v_hat) + eps)
                return m, v

            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            m_w0_hat = m_w0 / (1 - beta1 ** t)
            v_w0_hat = v_w0 / (1 - beta2 ** t)
            w0 -= LR * m_w0_hat / (np.sqrt(v_w0_hat) + eps)

            m_linear, v_linear = adam_step(linear, m_linear, v_linear, g_linear)
            m_embed,  v_embed  = adam_step(embed,  m_embed,  v_embed,  g_embed)

    # Write weights.bin
    # Layout: magic, d, K, C, w0, linear[d*256], embed[d*256*K]
    out = struct.pack("<4i", MAGIC, d, K, C)
    out += np.array([w0], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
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
    if (nw < 20 || hd[0] != 0x464D5F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K != 4) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 20 + 4L * (1 + d * 256 + d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *linear = p + 1;
    const float *embed  = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float emb[14 * 4];      // d * K
    float sum_v[4];         // K

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Load embeddings for this example
        for (int j = 0; j < d; j++) {
            const float *e = embed + ((long)j * 256 + xi[j]) * K;
            for (int kk = 0; kk < K; kk++) emb[j * K + kk] = e[kk];
        }

        // sum_v = sum_j emb[j]
        for (int kk = 0; kk < K; kk++) sum_v[kk] = 0.0f;
        for (int j = 0; j < d; j++) {
            for (int kk = 0; kk < K; kk++) sum_v[kk] += emb[j * K + kk];
        }

        // Linear part
        float score = w0;
        for (int j = 0; j < d; j++) score += linear[j * 256 + xi[j]];

        // Interaction part: sum_{i<j} <v_i, v_j>
        float inter = 0.0f;
        for (int i = 0; i < d; i++) {
            const float *vi = emb + i * K;
            for (int j = i + 1; j < d; j++) {
                const float *vj = emb + j * K;
                float dot = 0.0f;
                for (int kk = 0; kk < K; kk++) dot += vi[kk] * vj[kk];
                inter += dot;
            }
        }
        score += inter;

        // Predict class 1 if score > 0 else 0
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```