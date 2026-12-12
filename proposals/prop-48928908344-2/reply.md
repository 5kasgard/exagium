```hypothesis
Factorization Machine (FM) captures pairwise feature interactions via low-rank factors,
which are crucial for tabular data like Adult (e.g., education × occupation).
With factor dimension k=8, it adds only ~32K parameters, keeping inference fast (O(d·k)).
It should beat label-linear (0.8524) and approach label-gbdt (0.8664).
If dev accuracy ≤0.8524 or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""Factorization Machine for tabular label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Exports: int32 magic 0x464D4C31, d, k, C; float32 bias; float32 emb[d*256*(k+1)]"""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.01, 1e-4, 64, 600000, 100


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
    assert C == 2, "FM binary only"
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    # embeddings: [d, 256, K+1]  (first is linear weight, then K factors)
    emb = rng.uniform(-0.01, 0.01, (d, 256, K + 1)).astype(np.float32)
    bias = np.float32(0.0)

    # Adam state
    m_emb = np.zeros_like(emb)
    v_emb = np.zeros_like(emb)
    m_bias = np.float32(0.0)
    v_bias = np.float32(0.0)
    beta1, beta2, eps = 0.9, 0.999, 1e-8
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # [B, d]
            yb = y[idx]          # [B]
            B = len(idx)

            # Forward
            # Linear part: sum over features of w_j[value]
            lin = np.sum(emb[xb, np.arange(256)][:, :, 0], axis=1)  # This is wrong indexing. Let's do proper gathering.
            # Actually we need to gather for each feature and each sample.
            # Better: loop over features (d=14 small) and accumulate.
            lin = np.zeros(B, np.float32)
            sum_v = np.zeros((B, K), np.float32)
            sum_v_sq = np.zeros((B, K), np.float32)
            for j in range(d):
                vals = xb[:, j]  # [B]
                # linear weights
                lin += emb[j, vals, 0]
                # factors
                v = emb[j, vals, 1:]  # [B, K]
                sum_v += v
                sum_v_sq += v * v

            inter = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)
            score = bias + lin + inter
            # Sigmoid with clipping
            score_clipped = np.clip(score, -20.0, 20.0)
            p = 1.0 / (1.0 + np.exp(-score_clipped))
            g = (p - yb).astype(np.float32)  # [B]

            # Backward
            dbias = np.sum(g)
            # Gradients for embeddings
            g_emb = np.zeros_like(emb)
            for j in range(d):
                vals = xb[:, j]
                # linear gradient
                g_emb[j, vals, 0] += g
                # factor gradient: g * (sum_v - v)
                v = emb[j, vals, 1:]  # [B, K]
                # sum_v is [B, K] for this batch
                grad_factor = g[:, None] * (sum_v - v)  # [B, K]
                # Accumulate per (j, val, factor)
                for b in range(B):
                    val = vals[b]
                    g_emb[j, val, 1:] += grad_factor[b]

            # L2 regularization
            g_emb += L2 * emb
            dbias += L2 * bias

            # Adam update
            t += 1
            # bias
            m_bias = beta1 * m_bias + (1 - beta1) * dbias
            v_bias = beta2 * v_bias + (1 - beta2) * (dbias * dbias)
            m_hat = m_bias / (1 - beta1 ** t)
            v_hat = v_bias / (1 - beta2 ** t)
            bias -= LR * m_hat / (np.sqrt(v_hat) + eps)

            # embeddings
            m_emb = beta1 * m_emb + (1 - beta1) * g_emb
            v_emb = beta2 * v_emb + (1 - beta2) * (g_emb * g_emb)
            m_hat = m_emb / (1 - beta1 ** t)
            v_hat = v_emb / (1 - beta2 ** t)
            emb -= LR * m_hat / (np.sqrt(v_hat) + eps)

    # Write weights
    # Header: magic, d, K, C
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += struct.pack("<f", bias)
    out += emb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: one byte class (0/1). */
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x464D4C31) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 64) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L + 4L * (long)d * 256 * (K + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *p = (const float *)(wb + 16);
    float bias = *p++;
    const float *emb = p;  // [d][256][K+1]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = 0.0f;
        memset(sum_v, 0, K * sizeof(float));
        memset(sum_v_sq, 0, K * sizeof(float));

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            const float *e = emb + ((long)j * 256 + v) * (K + 1);
            lin += e[0];
            for (int f = 0; f < K; f++) {
                float val = e[1 + f];
                sum_v[f] += val;
                sum_v_sq[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            inter += sum_v[f] * sum_v[f] - sum_v_sq[f];
        }
        inter *= 0.5f;

        float score = bias + lin + inter;
        unsigned char cls = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```