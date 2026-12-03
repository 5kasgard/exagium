```hypothesis
Prototype classifier: per-class k-means centroids (K=5) with squared Euclidean distance.
Why: Captures non-linear class structure (multiple modes per digit) unlike linear models; far fewer prototypes than k-NN (50 vs 2867) so inference is ~3K ops/item. Deterministic with fixed seed.
Failure: If dev accuracy ≤ 0.961 (label-linear), prototypes add no value over linear separation.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
K = 5
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng):
    n, d = X.shape
    if n <= K:
        cents = X[:K].copy()
        if n < K:
            cents = np.vstack([cents, rng.uniform(0, 16, (K - n, d))])
        return cents
    # k-means++ init
    cents = np.empty((K, d), np.float32)
    cents[0] = X[rng.integers(n)]
    for k in range(1, K):
        dist2 = np.min(np.sum((X[:, None] - cents[:k])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        cents[k] = X[rng.choice(n, p=probs)]
    # Lloyd
    for _ in range(MAX_ITER):
        diff = X[:, None] - cents[None]
        dist2 = np.sum(diff**2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, np.int32)
        np.add.at(new_cents, assign, X)
        np.add.at(counts, assign, 1)
        mask = counts > 0
        new_cents[mask] /= counts[mask, None]
        # reinitialize empty clusters
        if not mask.all():
            empty = np.where(~mask)[0]
            far = np.argmax(np.min(dist2, axis=1))
            new_cents[empty] = X[far] + rng.normal(0, 0.01, (len(empty), d))
        shift = np.sqrt(np.sum((new_cents - cents)**2, axis=1)).max()
        cents = new_cents
        if shift < TOL:
            break
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    centroids = np.zeros((C, K, d), np.float32)
    for c in range(C):
        Xc = X[y == c]
        centroids[c] = kmeans(Xc, K, rng)
    # weights: magic, d, K, C, then centroids[C][K][d] as float32 LE
    magic = 0x50524F54  # 'PROT'
    hdr = struct.pack("<4i", magic, d, K, C)
    open(sys.argv[4], "wb").write(hdr + centroids.astype("<f4").tobytes())


if __name__ == "__main__":
    main()
```
```c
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
    if (C < 1 || C > 256 || K < 1 || d != 64 ||
        nw != 16 + 4L * (long)C * K * d) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *cents = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(d * sizeof(float));
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) buf[j] = (float)xi[j];
        float best_dist = 1e30f; unsigned char best_cls = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *cent = cents + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = buf[j] - cent[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) { best_dist = dist; best_cls = (unsigned char)c; }
            }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```