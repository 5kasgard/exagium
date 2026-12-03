```hypothesis
Factorization Machine (label-fm) with class-specific embeddings (k=8) captures pairwise feature interactions crucial for Adult (e.g., education×occupation, capital-gain×hours). It adds only ~64K params vs linear's ~7K, with inference cost O(C·d·k) ≈ 224 ops/item. Expected to beat label-linear's 0.8524 accuracy. If dev accuracy ≤0.853, the interaction modeling is insufficient for this task.
```
```python
"""Factorization Machine for tabular label tasks: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib+numpy. Encodes each byte value per feature with class-specific
embedding vectors (k=8) and linear weights. Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)).
Weights: magic 0x464D4C31, d, k, C; float32 linear[d][256][C], emb[d][256][k][C], bias[C]."""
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
    rng = np.random.default_rng(SEED)

    # Parameters: linear[d, 256, C], emb[d, 256, K, C], bias[C]
    linear = (rng.normal(0, 0.01, (d, 256, C))).astype(np.float32)
    emb = (rng.normal(0, 0.01, (d, 256, K, C))).astype(np.float32)
    bias = np.zeros(C, np.float32)

    params = [linear, emb, bias]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    n = X.shape[0]
    t = 0
    max_epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))

    for _ in range(max_epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            m = len(yb)

            # Forward
            scores = np.tile(bias, (m, 1))  # [m, C]
            # Linear part
            for f in range(d):
                scores += linear[f, xb[:, f], :]  # [m, C]

            # Interaction part per class
            for c in range(C):
                sum_v = np.zeros((m, K), np.float32)
                sum_v2 = np.zeros((m, K), np.float32)
                for f in range(d):
                    v = emb[f, xb[:, f], :, c]  # [m, K]
                    sum_v += v
                    sum_v2 += v * v
                inter = 0.5 * np.sum(sum_v * sum_v - sum_v2, axis=1)  # [m]
                scores[:, c] += inter

            # Softmax + cross-entropy gradient
            scores -= scores.max(axis=1, keepdims=True)
            exp_scores = np.exp(scores)
            probs = exp_scores / exp_scores.sum(axis=1, keepdims=True)
            probs[np.arange(m), yb] -= 1.0
            grad_scores = (probs / m).astype(np.float32)  # [m, C]

            # Backward
            dbias = grad_scores.sum(axis=0)  # [C]
            dlinear = np.zeros_like(linear)
            demb = np.zeros_like(emb)

            for c in range(C):
                g = grad_scores[:, c]  # [m]
                dbias[c] = g.sum()
                # Linear gradients
                for f in range(d):
                    vals = xb[:, f]
                    np.add.at(dlinear[f, :, c], vals, g)
                # Embedding gradients
                # Recompute sum_v per class for gradient
                sum_v = np.zeros((m, K), np.float32)
                for f in range(d):
                    sum_v += emb[f, xb[:, f], :, c]
                for f in range(d):
                    v = emb[f, xb[:, f], :, c]  # [m, K]
                    # dinter/dv = sum_v - v
                    gv = g[:, None] * (sum_v - v)  # [m, K]
                    np.add.at(demb[f, :, :, c], xb[:, f], gv)

            # L2 regularization
            dlinear += L2 * linear
            demb += L2 * emb

            grads = [dlinear, demb, dbias]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m1, v1 = state[i]
                m1 *= 0.9; m1 += 0.1 * gr
                v1 *= 0.999; v1 += 0.001 * gr * gr
                m_hat = m1 / (1 - 0.9 ** t)
                v_hat = v1 / (1 - 0.999 ** t)
                p -= LR * m_hat / (np.sqrt(v_hat) + 1e-8)

    # Pack weights: magic, d, K, C; linear[d*256*C]; emb[d*256*K*C]; bias[C]
    out = struct.pack("<4i", 0x464D4C31, d, K, C)
    out += linear.astype("<f4").tobytes()
    out += emb.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine inference: ./infer weights.bin in.rec N
 * Input record: d bytes (one per feature). Output: 1 byte class index (argmax).
 * Weights: magic 0x464D4C31, d, K, C; float32 linear[d][256][C], emb[d][256][K][C], bias[C]. */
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
    if (C < 1 || C > 256 || K < 1 || K > 64 || d < 1 || d > 256) {
        fprintf(stderr, "bad weights dims\n"); return 3;
    }
    long expected = 16L
        + 4L * d * 256 * C
        + 4L * d * 256 * K * C
        + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *linear = (const float *)(hd + 4);
    const float *emb = linear + (long)d * 256 * C;
    const float *bias = emb + (long)d * 256 * K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    float *sum_v = malloc(sizeof(float) * K);
    float *sum_v2 = malloc(sizeof(float) * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = bias[c];

        // Linear part
        for (int f = 0; f < d; f++) {
            const float *lf = linear + ((long)f * 256 + xi[f]) * C;
            for (int c = 0; c < C; c++) scores[c] += lf[c];
        }

        // Interaction part per class
        for (int c = 0; c < C; c++) {
            memset(sum_v, 0, sizeof(float) * K);
            memset(sum_v2, 0, sizeof(float) * K);
            for (int f = 0; f < d; f++) {
                const float *ef = emb + (((long)f * 256 + xi[f]) * K + 0) * C + c;
                for (int kk = 0; kk < K; kk++) {
                    float v = ef[(long)kk * C];
                    sum_v[kk] += v;
                    sum_v2[kk] += v * v;
                }
            }
            float inter = 0.0f;
            for (int kk = 0; kk < K; kk++) inter += sum_v[kk] * sum_v[kk] - sum_v2[kk];
            scores[c] += 0.5f * inter;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```