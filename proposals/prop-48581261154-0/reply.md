```hypothesis
Family: label-proto (prototype-based classifier). Learns K=5 prototypes per class via k-means on the 64-d pixel vectors (0-16 range). Inference computes squared L2 distance to all 50 prototypes and picks the class of the nearest. Why it should work: optdigits has clear cluster structure per digit; prototypes capture non-linear boundaries that linear models miss, while being far smaller/faster than MLPs or GBDTs. Expected: >0.97 dev accuracy at <3000 Ir/item. Failure mode: if k-means converges to poor local optima or 5 prototypes cannot cover within-class variance.
```
```python
"""label-proto: prototype classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Per-class k-means with K=5.
Weights: magic 0x50524F54, d, K, C; float32 centroids[C*K][d] (row-major)."""
import json, struct, sys

import numpy as np

SEED, K = 1, 5
MAX_ITER, TOL = 100, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng):
    """X: (n, d) float64. Returns (K, d) float64 centroids."""
    n, d = X.shape
    if n <= K:
        cents = X[:K].copy()
        if n < K:
            cents = np.vstack([cents, rng.uniform(0, 16, (K - n, d))])
        return cents
    # k-means++ init
    cents = np.empty((K, d), np.float64)
    cents[0] = X[rng.integers(n)]
    for k in range(1, K):
        dist2 = np.min(np.sum((X[:, None] - cents[:k]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[k] = X[rng.choice(n, p=probs)]
    # Lloyd
    for _ in range(MAX_ITER):
        diff = X[:, None] - cents[None]          # (n, K, d)
        dist2 = np.sum(diff ** 2, axis=2)        # (n, K)
        assign = np.argmin(dist2, axis=1)        # (n,)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, np.int64)
        np.add.at(new_cents, assign, X)
        np.add.at(counts, assign, 1)
        mask = counts > 0
        new_cents[mask] /= counts[mask, None]
        if not mask.all():
            # reinit empty clusters randomly
            new_cents[~mask] = X[rng.integers(n, size=(~mask).sum())]
        shift = np.sqrt(np.sum((new_cents - cents) ** 2))
        cents = new_cents
        if shift < TOL:
            break
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = card["input"]["bytes"], card["classes"]

    rng = np.random.default_rng(SEED)
    centroids = np.empty((C * K, d), np.float64)
    for c in range(C):
        Xc = X[y == c].astype(np.float64)
        # per-class seed for determinism
        rc = np.random.default_rng(SEED + c + 1)
        cents = kmeans(Xc, K, rc)
        centroids[c * K:(c + 1) * K] = cents

    # pack weights
    cent_f32 = centroids.astype(np.float32)
    hdr = struct.pack("<4i", 0x50524F54, d, K, C)
    open(sys.argv[4], "wb").write(hdr + cent_f32.tobytes())


if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: 1 byte class (nearest prototype). */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header dims\n"); return 3; }
    long expected = 16 + 4L * (long)C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld expect %ld\n", nw, expected); return 3; }
    const float *cent = (const float *)(hd + 4);      // [C*K][d]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) buf[j] = (float)xi[j];
        float best_dist = 1e30f; int best_idx = 0;
        for (int p = 0; p < C * K; p++) {
            const float *c = cent + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = buf[j] - c[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_idx = p; }
        }
        unsigned char cls = (unsigned char)(best_idx / K);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```