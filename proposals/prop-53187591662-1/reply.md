```hypothesis
Field-aware Factorization Machine (FFM) with k=8 embeddings captures pairwise feature interactions crucial for tabular data like Adult, while remaining extremely fast at inference (O(d^2*k) dot products). The raw 14-byte features (256 values each) map naturally to FFM's field structure. Expected dev accuracy ≥0.865 (beating label-gbdt's 0.8664 or matching at ~1/5 the instructions). Failure: accuracy ≤0.855 or Ir/item ≥5000.
```

```python
"""Field-aware Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Weight format: magic 0x46464D31, d, k, C=1; float32 w0, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

SEED, K, LR, L2, BATCH, EPOCHS = 1, 8, 0.02, 0.001, 256, 30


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    w0 = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    m_w0, v_w0 = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(embed), np.zeros_like(embed)
    t = 0
    beta1, beta2, eps = 0.9, 0.999, 1e-8

    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = len(yb)

            # Forward: logit = w0 + sum_j linear[j, x_j] + sum_{j1<j2} <e[j1,x_j1], e[j2,x_j2]>
            logit = np.full(bsz, w0, dtype=np.float32)
            for j in range(d):
                logit += linear[j, xb[:, j]]
            for j1 in range(d):
                e1 = embed[j1, xb[:, j1]]  # (bsz, K)
                for j2 in range(j1 + 1, d):
                    e2 = embed[j2, xb[:, j2]]
                    logit += np.sum(e1 * e2, axis=1)

            p = sigmoid(logit)
            grad = (p - yb).astype(np.float32)  # (bsz,)

            # Backward
            gw0 = np.mean(grad)
            g_lin = np.zeros_like(linear)
            g_emb = np.zeros_like(embed)

            for j in range(d):
                vals = xb[:, j]
                for v in range(256):
                    mask = (vals == v)
                    if np.any(mask):
                        g_lin[j, v] = np.mean(grad[mask])

            for j1 in range(d):
                e1 = embed[j1, xb[:, j1]]
                for j2 in range(j1 + 1, d):
                    e2 = embed[j2, xb[:, j2]]
                    # grad wrt e1: grad * e2, grad wrt e2: grad * e1
                    g = grad[:, None]  # (bsz, 1)
                    for v1 in range(256):
                        mask1 = (xb[:, j1] == v1)
                        if np.any(mask1):
                            g_emb[j1, v1] += np.sum(g[mask1] * e2[mask1], axis=0)
                    for v2 in range(256):
                        mask2 = (xb[:, j2] == v2)
                        if np.any(mask2):
                            g_emb[j2, v2] += np.sum(g[mask2] * e1[mask2], axis=0)

            # L2 regularization
            g_lin += L2 * linear
            g_emb += L2 * embed

            t += 1
            # Adam updates
            m_w0 = beta1 * m_w0 + (1 - beta1) * gw0
            v_w0 = beta2 * v_w0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (m_w0 / (1 - beta1 ** t)) / (np.sqrt(v_w0 / (1 - beta2 ** t)) + eps)

            m_lin = beta1 * m_lin + (1 - beta1) * g_lin
            v_lin = beta2 * v_lin + (1 - beta2) * g_lin * g_lin
            linear -= LR * (m_lin / (1 - beta1 ** t)) / (np.sqrt(v_lin / (1 - beta2 ** t)) + eps)

            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * g_emb * g_emb
            embed -= LR * (m_emb / (1 - beta1 ** t)) / (np.sqrt(v_emb / (1 - beta2 ** t)) + eps)

    # Pack weights
    out = struct.pack("<4i", 0x46464D31, d, K, 1)
    out += np.array([w0], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* FFM inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (0/1). */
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
    if (nw < 16 || hd[0] != 0x46464D31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 1 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *e1 = malloc(sizeof(float) * K);
    float *e2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float logit = w0;
        for (int j = 0; j < d; j++) logit += linear[(long)j * 256 + xi[j]];

        for (int j1 = 0; j1 < d; j1++) {
            const float *emb1 = embed + ((long)j1 * 256 + xi[j1]) * K;
            for (int u = 0; u < K; u++) e1[u] = emb1[u];
            for (int j2 = j1 + 1; j2 < d; j2++) {
                const float *emb2 = embed + ((long)j2 * 256 + xi[j2]) * K;
                float dot = 0.0f;
                for (int u = 0; u < K; u++) dot += e1[u] * emb2[u];
                logit += dot;
            }
        }

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```