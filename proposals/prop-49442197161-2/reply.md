```hypothesis
Factorization Machine (FM) with rank-8 latent vectors captures pairwise feature interactions critical for tabular data (e.g., education×occupation, capital-gain×hours-per-week) while retaining linear-model speed via the O(d·K) factorization trick. It should beat label-linear (0.8524) by modeling interactions that linear models miss, and beat label-gbdt (0.8664) on CPU cost. If dev accuracy ≤0.8524, the rank-8 factorization is insufficient or interactions don't help this task.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Input: 14-byte records (ordinal quantiles / categorical indices).
Model: bias + sum_j w[j][x_j] + 0.5*sum_f((sum_j v[j][x_j][f])^2 - sum_j v[j][x_j][f]^2). Binary logit, predict >0 => class 1.
Adam lr=0.03, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Exports: magic, d, K, C, bias, w[d][256], v[d][256][K]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 0.03, 1e-4, 64, 600000, 100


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
    d = card["input"]["bytes"]
    C = card["classes"]
    assert C == 2
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    bias = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    v = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    m_bias, v_bias = 0.0, 0.0
    m_w, v_w = np.zeros_like(w), np.zeros_like(w)
    m_v, v_v = np.zeros_like(v), np.zeros_like(v)
    t = 0

    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb = X[idx]
            yb = y[idx]
            B = len(idx)

            linear = np.full(B, bias, dtype=np.float32)
            for j in range(d):
                linear += w[j, xb[:, j]]

            sum_v = np.zeros((B, K), dtype=np.float32)
            sum_v_sq = np.zeros((B, K), dtype=np.float32)
            for j in range(d):
                v_j = v[j, xb[:, j], :]
                sum_v += v_j
                sum_v_sq += v_j * v_j
            interaction = 0.5 * np.sum(sum_v * sum_v - sum_v_sq, axis=1)

            score = linear + interaction
            p = 1.0 / (1.0 + np.exp(-score))
            grad = (p - yb).astype(np.float32)

            g_bias = np.sum(grad)
            g_w = np.zeros_like(w)
            g_v = np.zeros_like(v)
            for j in range(d):
                np.add.at(g_w[j], xb[:, j], grad)
                diff = grad[:, None] * (sum_v - v[j, xb[:, j], :])
                np.add.at(g_v[j], xb[:, j], diff)

            g_w += L2 * w
            g_v += L2 * v

            t += 1
            m_bias = 0.9 * m_bias + 0.1 * g_bias
            v_bias = 0.999 * v_bias + 0.001 * g_bias * g_bias
            bias -= LR * (m_bias / (1 - 0.9 ** t)) / (np.sqrt(v_bias / (1 - 0.999 ** t)) + 1e-8)

            m_w = 0.9 * m_w + 0.1 * g_w
            v_w = 0.999 * v_w + 0.001 * g_w * g_w
            w -= LR * (m_w / (1 - 0.9 ** t)) / (np.sqrt(v_w / (1 - 0.999 ** t)) + 1e-8)

            m_v = 0.9 * m_v + 0.1 * g_v
            v_v = 0.999 * v_v + 0.001 * g_v * g_v
            v -= LR * (m_v / (1 - 0.9 ** t)) / (np.sqrt(v_v / (1 - 0.999 ** t)) + 1e-8)

    out = struct.pack("<4i", 0x464D3100, d, K, C)
    out += np.array([bias], dtype=np.float32).tobytes()
    out += w.astype("<f4").tobytes()
    out += v.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (d=14). Output: 1 byte class (0/1).
 * Weights: magic=0x464D3100, d, K, C=2, bias, w[d][256], v[d][256][K] (all float32 LE). */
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
    if (nw < 16 || hd[0] != 0x464D3100) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d != 14 || K < 1 || K > 32) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * (1 + (long)d * 256 + (long)d * 256 * K);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *p = (const float *)(hd + 4);
    float bias = p[0];
    const float *w = p + 1;
    const float *v = w + (long)d * 256;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v_sq = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float linear = bias;
        for (int f = 0; f < K; f++) { sum_v[f] = 0.0f; sum_v_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char b = xi[j];
            linear += w[(long)j * 256 + b];
            const float *v_jb = v + ((long)j * 256 + b) * K;
            for (int f = 0; f < K; f++) {
                float vf = v_jb[f];
                sum_v[f] += vf;
                sum_v_sq[f] += vf * vf;
            }
        }

        float interaction = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = sum_v[f];
            interaction += s * s - sum_v_sq[f];
        }
        interaction *= 0.5f;

        float score = linear + interaction;
        unsigned char best = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```