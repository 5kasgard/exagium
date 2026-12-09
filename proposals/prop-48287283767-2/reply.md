```hypothesis
Family: label-fm (Factorization Machine of degree 2).
Why: The Adult dataset has 14 mixed-type features; pairwise interactions (e.g., education × occupation) are known to be predictive. A rank-8 FM adds only ~32 k parameters and ~250 FLOPs/item, keeping inference near label-linear speed while modeling interactions. The linear baseline (label-linear) ignores interactions; FM should close much of the gap to label-gbdt.
Failure signal: If dev accuracy ≤ 0.8524 (label-linear) or inference cost > 2× label-linear, the family does not justify its complexity.
```
```python
"""Factorization Machine (degree 2) for tabular label tasks with byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x464D3231, d, k, C=2, float32 w0, w[d][256], e[d][256][k]."""
import json, math, struct, sys

import numpy as np

K = 8
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 1e-2, 1e-4, 64, 600000, 100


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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    w0 = np.float32(0.0)
    w = np.zeros((d, 256), dtype=np.float32)
    e = (rng.normal(0, 0.01, (d, 256, K))).astype(np.float32)

    # Adam state
    mw0, vw0 = np.float32(0.0), np.float32(0.0)
    mw, vw = np.zeros_like(w), np.zeros_like(w)
    me, ve = np.zeros_like(e), np.zeros_like(e)

    t = 0
    epochs = min(MAX_EPOCHS, math.ceil(SAMPLES / n))
    for _ in range(epochs):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            xb, yb = X[idx], y[idx]
            bsz = xb.shape[0]

            # Forward
            lin = w0 + np.sum(w[np.arange(d)[:, None], xb.T], axis=0)  # (bsz,)
            sum_emb = np.zeros((bsz, K), dtype=np.float32)
            sum_emb_sq = np.zeros((bsz, K), dtype=np.float32)
            for j in range(d):
                emb = e[j, xb[:, j]]  # (bsz, K)
                sum_emb += emb
                sum_emb_sq += emb * emb
            inter = 0.5 * np.sum(sum_emb * sum_emb - sum_emb_sq, axis=1)
            z = lin + inter
            p = 1.0 / (1.0 + np.exp(-z))
            dz = (p - yb).astype(np.float32)  # (bsz,)

            # Gradients
            gw0 = np.mean(dz)
            gw = np.zeros_like(w)
            ge = np.zeros_like(e)
            for j in range(d):
                vals = xb[:, j]
                np.add.at(gw[j], vals, dz)
                # interaction gradient: dz * (sum_emb - emb)
                emb = e[j, vals]  # (bsz, K)
                diff = (sum_emb - emb) * dz[:, None]
                np.add.at(ge[j], vals, diff)

            # L2
            gw += 2 * L2 * w
            ge += 2 * L2 * e

            # Adam update
            t += 1
            beta1, beta2 = 0.9, 0.999
            eps = 1e-8

            mw0 = beta1 * mw0 + (1 - beta1) * gw0
            vw0 = beta2 * vw0 + (1 - beta2) * gw0 * gw0
            w0 -= LR * (mw0 / (1 - beta1 ** t)) / (np.sqrt(vw0 / (1 - beta2 ** t)) + eps)

            mw = beta1 * mw + (1 - beta1) * gw
            vw = beta2 * vw + (1 - beta2) * gw * gw
            w -= LR * (mw / (1 - beta1 ** t)) / (np.sqrt(vw / (1 - beta2 ** t)) + eps)

            me = beta1 * me + (1 - beta1) * ge
            ve = beta2 * ve + (1 - beta2) * ge * ge
            e -= LR * (me / (1 - beta1 ** t)) / (np.sqrt(ve / (1 - beta2 ** t)) + eps)

    # Pack weights
    out = struct.pack("<4i", 0x464D3231, d, K, 2)
    out += struct.pack("<f", w0)
    out += w.astype("<f4").tobytes()
    out += e.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Factorization Machine (degree 2) inference for tabular label tasks.
 * ./infer weights.bin in.rec N
 * Each input record: d bytes (uint8). Output: 1 byte class (0 or 1). */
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
    if (hd[0] != 0x464D3231) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C != 2 || d < 1 || K < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    size_t expected = 16 + 4 + (size_t)d * 256 * 4 + (size_t)d * 256 * K * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    const float *p = (const float *)(hd + 4);
    float w0 = *p++;
    const float *w = p; p += d * 256;
    const float *e = p;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sum_emb = (float *)malloc(K * sizeof(float));
    float *sum_emb_sq = (float *)malloc(K * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float lin = w0;
        for (int f = 0; f < K; f++) { sum_emb[f] = 0.0f; sum_emb_sq[f] = 0.0f; }

        for (int j = 0; j < d; j++) {
            unsigned char v = xi[j];
            lin += w[j * 256 + v];
            const float *emb = e + ((size_t)j * 256 + v) * K;
            for (int f = 0; f < K; f++) {
                float val = emb[f];
                sum_emb[f] += val;
                sum_emb_sq[f] += val * val;
            }
        }

        float inter = 0.0f;
        for (int f = 0; f < K; f++) {
            float s = sum_emb[f];
            inter += 0.5f * (s * s - sum_emb_sq[f]);
        }
        float score = lin + inter;
        unsigned char pred = (score > 0.0f) ? 1 : 0;
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```