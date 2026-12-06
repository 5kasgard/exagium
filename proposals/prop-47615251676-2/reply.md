```hypothesis
Factorization Machines (FM) capture pairwise feature interactions via low-rank embeddings, which are crucial for tabular data like Adult where feature combinations (e.g., education × occupation) strongly predict income. Linear models miss these interactions; GBDT/MLP capture them but at higher compute cost. A small FM (k=4) adds only ~18K parameters, trains fast with Adam, and inference requires just 91 dot products of size 4 per item. If dev accuracy does not exceed label-linear (0.8524) or inference cost exceeds label-linear significantly, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Exports: int32 magic 0x464D3100, d, k, 1; float32 bias, linear[d][256], emb[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 4
SEED, LR, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 64, 600000, 100
BETA1, BETA2, EPS = 0.9, 0.999, 1e-8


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
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)  # 0 or 1
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Initialize parameters
    bias = np.float32(0.0)
    linear = rng.normal(0, 0.01, (d, 256)).astype(np.float32)
    emb = rng.normal(0, 0.01 / math.sqrt(K), (d, 256, K)).astype(np.float32)

    # Adam state
    m_bias, v_bias = np.float32(0.0), np.float32(0.0)
    m_lin, v_lin = np.zeros_like(linear), np.zeros_like(linear)
    m_emb, v_emb = np.zeros_like(emb), np.zeros_like(emb)
    t = 0

    # Precompute pair indices for interactions
    pairs = [(j1, j2) for j1 in range(d) for j2 in range(j1 + 1, d)]

    for epoch in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = len(yb)

            # Forward
            scores = np.full(B, bias, dtype=np.float32)
            # linear part
            for j in range(d):
                scores += linear[j, xb[:, j]]
            # interaction part
            for j1, j2 in pairs:
                e1 = emb[j1, xb[:, j1]]   # (B, K)
                e2 = emb[j2, xb[:, j2]]   # (B, K)
                scores += np.sum(e1 * e2, axis=1)

            # Logistic loss gradient w.r.t scores
            # p = sigmoid(scores), loss = -[y log p + (1-y) log(1-p)]
            # dL/ds = p - y
            p = 1.0 / (1.0 + np.exp(-scores))
            grad_score = (p - yb).astype(np.float32)  # (B,)

            # Backward
            # bias
            g_bias = grad_score.mean()
            # linear
            g_lin = np.zeros_like(linear)
            for j in range(d):
                for val in range(256):
                    mask = (xb[:, j] == val)
                    if np.any(mask):
                        g_lin[j, val] = grad_score[mask].mean()
            # emb
            g_emb = np.zeros_like(emb)
            for j1, j2 in pairs:
                e1 = emb[j1, xb[:, j1]]   # (B, K)
                e2 = emb[j2, xb[:, j2]]   # (B, K)
                # dL/d e1 = grad_score * e2, dL/d e2 = grad_score * e1
                g1 = grad_score[:, None] * e2
                g2 = grad_score[:, None] * e1
                # accumulate per (j, val)
                for val in range(256):
                    mask = (xb[:, j1] == val)
                    if np.any(mask):
                        g_emb[j1, val] += g1[mask].mean(axis=0)
                for val in range(256):
                    mask = (xb[:, j2] == val)
                    if np.any(mask):
                        g_emb[j2, val] += g2[mask].mean(axis=0)

            # Adam update
            t += 1
            # bias
            m_bias = BETA1 * m_bias + (1 - BETA1) * g_bias
            v_bias = BETA2 * v_bias + (1 - BETA2) * (g_bias * g_bias)
            m_hat = m_bias / (1 - BETA1 ** t)
            v_hat = v_bias / (1 - BETA2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + EPS)
            # linear
            m_lin = BETA1 * m_lin + (1 - BETA1) * g_lin
            v_lin = BETA2 * v_lin + (1 - BETA2) * (g_lin * g_lin)
            m_hat_lin = m_lin / (1 - BETA1 ** t)
            v_hat_lin = v_lin / (1 - BETA2 ** t)
            linear -= LR * m_hat_lin / (np.sqrt(v_hat_lin) + EPS)
            # emb
            m_emb = BETA1 * m_emb + (1 - BETA1) * g_emb
            v_emb = BETA2 * v_emb + (1 - BETA2) * (g_emb * g_emb)
            m_hat_emb = m_emb / (1 - BETA1 ** t)
            v_hat_emb = v_emb / (1 - BETA2 ** t)
            emb -= LR * m_hat_emb / (np.sqrt(v_hat_emb) + EPS)

    # Write weights
    magic = 0x464D3100  # 'FM1\0'
    out = struct.pack("<4i", magic, d, K, 1)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2];
    /* hd[3] is reserved (1 for binary) */
    long expected = 16 + 4L + 4L * d * 256 + 4L * d * 256 * K;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *p = (const float *)(hd + 4);
    float bias = *p++;
    const float *linear = p; p += d * 256;
    const float *emb = p;  /* p += d * 256 * K; */

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float score = bias;
        /* linear part */
        for (int j = 0; j < d; j++) score += linear[j * 256 + xi[j]];
        /* interaction part */
        for (int j1 = 0; j1 < d; j1++) {
            const float *e1 = emb + (j1 * 256 + xi[j1]) * K;
            for (int j2 = j1 + 1; j2 < d; j2++) {
                const float *e2 = emb + (j2 * 256 + xi[j2]) * K;
                for (int kk = 0; kk < K; kk++) score += e1[kk] * e2[kk];
            }
        }
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```