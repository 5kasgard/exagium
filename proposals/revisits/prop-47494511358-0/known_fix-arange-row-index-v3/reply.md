```hypothesis
Family: label-poly2 (degree-2 polynomial logistic regression). Why: Optdigits pixels have spatial structure; pairwise interactions capture strokes and curves that linear models miss. 64 ordinal inputs → 2145 features (bias + linear + quadratic + cross terms). One matmul at inference, no hidden-layer nonlinearity, so latency stays near label-linear. Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
"""label-poly2: degree-2 polynomial logistic regression for ordinal byte features.
python3 -s -P train.py card.json train.in train.key weights.bin
Encoding: per-byte z-score (mean/std from train). Features: [1, z_i, z_i^2, z_i*z_j (i<j)].
Adam lr=3e-3, L2=1e-4, batch=64, epochs=min(100, ceil(600000/n)). Seed=1 deterministic.
Weights format: int32 magic=0x324C4F50, d, C, k; float32 E[d][256]; float32 W[k][C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
MAGIC = 0x324C4F50  # "POL2" little-endian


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
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # Build per-byte encoding tables (z-score for ordinal)
    E = np.zeros((d, 256), dtype=np.float32)
    for j, t in enumerate(card["input"]["types"]):
        v = X[:, j].astype(np.float64)
        if t == "ordinal":
            mu, sd = v.mean(), v.std() or 1.0
            E[j] = ((np.arange(256) - mu) / sd).astype(np.float32)
        else:
            vals = np.unique(X[:, j])
            # Not expected for optdigits, but handle anyway
            for val in vals:
                E[j, val] = 1.0

    # Encode training data
    Z = E[np.arange(d), X.T].T  # (n, d)
    n = Z.shape[0]

    # Polynomial feature count: k = 1 + 2*d + d*(d-1)//2
    k = 1 + 2 * d + d * (d - 1) // 2

    # Precompute polynomial features (n=2867, k=2145 → ~24 MB, fine)
    poly = np.ones((n, k), dtype=np.float32)
    poly[:, 1:1 + d] = Z                          # linear
    poly[:, 1 + d:1 + 2 * d] = Z * Z              # quadratic
    idx = 1 + 2 * d
    for i in range(d):
        zi = Z[:, i]
        for j in range(i + 1, d):
            poly[:, idx] = zi * Z[:, j]
            idx += 1

    # Initialize weights (k, C)
    W = (rng.uniform(-1, 1, (k, C)) * math.sqrt(6.0 / k)).astype(np.float32)
    params = [W]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]

    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx_batch = order[s:s + BATCH]
            z, yy = poly[idx_batch], y[idx_batch]

            S = z @ W
            S -= S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)

            grad = z.T @ g + L2 * W

            t += 1
            for i, (p, gr) in enumerate(zip(params, [grad])):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)

    # Export: magic, d, C, k; E[d][256]; W[k][C]
    out = struct.pack("<4i", MAGIC, d, C, k)
    out += E.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-poly2 inference: ./infer weights.bin in.rec N
 * Weights: int32 magic=0x324C4F50, d, C, k; float32 E[d][256]; float32 W[k][C].
 * Input record: d bytes. Output record: 1 byte class (argmax, first max wins). */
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
    if (nw < 16 || hd[0] != 0x324C4F50) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], k = hd[3];
    long expected = 16L + 4L * d * 256 + 4L * k * C;
    if (C < 1 || C > 256 || nw != expected) {
        fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3;
    }
    const float *E = (const float *)(hd + 4);
    const float *W = E + (long)d * 256;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *z = malloc(sizeof(float) * d);
    float *feat = malloc(sizeof(float) * k);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t len; const unsigned char *xi = next_rec(x, nx, &pos, &len);
        if ((int)len != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, len, d); return 3; }

        /* Encode bytes to z-scored values */
        for (int j = 0; j < d; j++) z[j] = E[(long)j * 256 + xi[j]];

        /* Build polynomial features: [1, z_i, z_i^2, z_i*z_j (i<j)] */
        feat[0] = 1.0f;
        for (int j = 0; j < d; j++) feat[1 + j] = z[j];
        for (int j = 0; j < d; j++) feat[1 + d + j] = z[j] * z[j];
        int idx = 1 + 2 * d;
        for (int i1 = 0; i1 < d; i1++) {
            float zi = z[i1];
            for (int i2 = i1 + 1; i2 < d; i2++) {
                feat[idx++] = zi * z[i2];
            }
        }

        /* Scores = feat @ W */
        for (int c = 0; c < C; c++) scores[c] = 0.0f;
        for (int f = 0; f < k; f++) {
            float fv = feat[f];
            const float *wf = W + (long)f * C;
            for (int c = 0; c < C; c++) scores[c] += fv * wf[c];
        }

        /* Argmax (first max wins) */
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```