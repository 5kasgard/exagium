```hypothesis
Factorization Machine (label-fm): learns pairwise feature interactions via low-rank embeddings (k=8) on the 14 pre-binned features. Adult has strong categorical interactions (e.g., education×occupation, marital×relationship) that linear models miss; FM captures these with O(d·k) params and inference cost. Beats label-linear (0.8524) toward GBDT (0.8664) at ~2× linear cost. Fails if dev accuracy ≤ 0.853.
```
```python
"""Factorization Machine for tabular label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy only.
Encoding: each of the d=14 input bytes is a categorical feature with 256 values.
Model: bias + linear weights per (feature,value) + k-dim embedding per (feature,value).
Interaction: 0.5 * ( (sum_emb)^2 - sum_emb_sq ). Logit = linear + interaction.
Adam lr=1e-2, L2=1e-4, batch=256, epochs=min(50, ceil(300000/n)).
Weights: int32 magic 0x464D31, d, k, C=2; float32 bias, linear[d][256], embed[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 256, 300000, 50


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
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Parameters
    bias = np.float32(0.0)
    linear = np.zeros((d, 256), dtype=np.float32)
    embed = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mb, vb = 0.0, 0.0
    ml, vl = np.zeros_like(linear), np.zeros_like(linear)
    me, ve = np.zeros_like(embed), np.zeros_like(embed)
    t = 0

    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]          # (B, d)
            yb = y[idx]          # (B,)
            B = xb.shape[0]

            # Forward
            lin = bias + np.sum([linear[j, xb[:, j]] for j in range(d)], axis=0)
            sum_emb = np.zeros((B, K), dtype=np.float32)
            sum_emb_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                e = embed[j, xb[:, j]]           # (B, K)
                sum_emb += e
                sum_emb_sq += e * e
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            logit = lin + inter
            p = 1.0 / (1.0 + np.exp(-logit))
            # BCE gradient w.r.t logit
            dlogit = (p - yb).astype(np.float32) / B

            # Gradients
            g_bias = np.sum(dlogit)
            g_linear = np.zeros_like(linear)
            g_embed = np.zeros_like(embed)
            for j in range(d):
                np.add.at(g_linear[j], xb[:, j], dlogit)
                e = embed[j, xb[:, j]]           # (B, K)
                grad_e = dlogit[:, None] * (sum_emb - e)  # (B, K)
                for u in range(K):
                    np.add.at(g_embed[j, :, u], xb[:, j], grad_e[:, u])

            # L2 regularization (skip bias)
            g_linear += L2 * linear
            g_embed += L2 * embed

            # Adam update
            t += 1
            # bias
            mb = 0.9 * mb + 0.1 * g_bias
            vb = 0.999 * vb + 0.001 * g_bias * g_bias
            bias -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
            # linear
            ml = 0.9 * ml + 0.1 * g_linear
            vl = 0.999 * vl + 0.001 * g_linear * g_linear
            linear -= LR * (ml / (1 - 0.9 ** t)) / (np.sqrt(vl / (1 - 0.999 ** t)) + 1e-8)
            # embed
            me = 0.9 * me + 0.1 * g_embed
            ve = 0.999 * ve + 0.001 * g_embed * g_embed
            embed -= LR * (me / (1 - 0.9 ** t)) / (np.sqrt(ve / (1 - 0.999 ** t)) + 1e-8)

    # Write weights
    magic = 0x464D31  # "FM1"
    out = struct.pack("<4i", magic, d, K, C)
    out += np.array([bias], dtype="<f4").tobytes()
    out += linear.astype("<f4").tobytes()
    out += embed.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input: d bytes per record (d=14). Output: 1 byte class (0 or 1).
 * Weights: magic 0x464D31, d, k, C=2; float32 bias, linear[d][256], embed[d][256][k]. */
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
    if (C != 2 || d < 1 || d > 256 || K < 1 || K > 64) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 * (1 + K));
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *linear = p + 1;
    const float *embed = linear + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = malloc(sizeof(float) * K);
    float *sum_emb_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = bias;
        for (int u = 0; u < K; u++) { sum_emb[u] = 0.0f; sum_emb_sq[u] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += linear[(long)j * 256 + v];
            const float *e = embed + ((long)j * 256 + v) * K;
            for (int u = 0; u < K; u++) {
                float val = e[u];
                sum_emb[u] += val;
                sum_emb_sq[u] += val * val;
            }
        }

        float inter = 0.0f;
        for (int u = 0; u < K; u++) {
            float s = sum_emb[u];
            inter += s * s - sum_emb_sq[u];
        }
        inter *= 0.5f;
        float logit = lin + inter;

        unsigned char pred = (logit > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```