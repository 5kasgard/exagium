```hypothesis
A Learning Vector Quantization (LVQ) prototype classifier with 5 prototypes per class (50 total) will achieve >0.98 accuracy on optdigits dev at lower instruction cost than label-gbdt. Prototypes capture non-linear boundaries with O(P*d) inference (P=50, d=64) vs GBRT's tree traversal. If dev accuracy < 0.97 or Ir/item > 50000, the hypothesis fails.
```
```python
"""Label LVQ prototype classifier: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns 5 prototypes per class via LVQ1 on z-scored features.
Weights: int32 magic 0x3151564C, d, P, C; float32 mean[d], std[d]; float32 proto[C*P][d]."""
import json, math, struct, sys

import numpy as np

P_PER_CLASS = 5
SEED, EPOCHS, LR_INIT, LR_FINAL = 1, 30, 0.1, 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_init(X, y, C, P, rng):
    """Return prototypes [C*P, d] initialized by k-means per class."""
    n, d = X.shape
    protos = np.zeros((C * P, d), np.float32)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        # k-means++ init (deterministic via rng)
        cents = np.zeros((P, d), np.float32)
        idx = rng.integers(len(Xc))
        cents[0] = Xc[idx]
        for p in range(1, P):
            dists = np.min(np.sum((Xc[:, None] - cents[:p]) ** 2, axis=2), axis=1)
            probs = dists / (dists.sum() + 1e-12)
            idx = rng.choice(len(Xc), p=probs)
            cents[p] = Xc[idx]
        # Lloyd's iterations (few, deterministic)
        for _ in range(10):
            assign = np.argmin(np.sum((Xc[:, None] - cents) ** 2, axis=2), axis=1)
            for p in range(P):
                mask = assign == p
                if mask.any():
                    cents[p] = Xc[mask].mean(axis=0)
        protos[c * P:(c + 1) * P] = cents
    return protos


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Z-score per feature (ordinal only per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xz = ((X - mu) / sd).astype(np.float32)

    # Init prototypes
    protos = kmeans_init(Xz, y, C, P_PER_CLASS, rng)

    # LVQ1 training
    n = len(Xz)
    for ep in range(EPOCHS):
        lr = LR_INIT * (1 - ep / EPOCHS) + LR_FINAL * (ep / EPOCHS)
        order = rng.permutation(n)
        for i in order:
            x = Xz[i]
            yi = y[i]
            # squared Euclidean distance to all prototypes
            dists = np.sum((protos - x) ** 2, axis=1)
            best = int(np.argmin(dists))
            best_class = best // P_PER_CLASS
            if best_class == yi:
                protos[best] += lr * (x - protos[best])
            else:
                protos[best] -= lr * (x - protos[best])

    # Write weights
    magic = 0x3151564C  # 'LVQ1'
    out = struct.pack("<4i", magic, d, P_PER_CLASS, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Label LVQ prototype classifier: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, class of nearest prototype. */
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
    if (nw < 16 || hd[0] != 0x3151564C) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || P != 5 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16L + (long)d * 4 * 2 + (long)C * P * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *protos = sd + d;
    int Ptotal = C * P;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xz[j] = (xi[j] - mu[j]) / sd[j];

        float best_dist = 1e30f; int best_idx = 0;
        for (int p = 0; p < Ptotal; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xz[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_idx = p; }
        }
        unsigned char cls = (unsigned char)(best_idx / P);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```