```hypothesis
Family: label-proto (prototype-based classifier with k-means per class).
Why: Optdigits has multi-modal classes (different writing styles per digit). A linear model (0.9613) cannot capture this; k-NN (0.9718) does but is slow (2.2M Ir/item). Learning a few prototypes per class (e.g., K=4) gives non-linear boundaries at k-NN-like accuracy with 40×64 distance ops/item (~1/70 the cost of full k-NN).
Failure signal: Dev accuracy ≤ 0.962 (no meaningful gain over label-linear) or Ir/item > 10000 (not cost-effective).
```

```python
import json, struct, sys

import numpy as np

SEED, K, MAX_ITER = 1, 4, 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(X, K, rng):
    n, d = X.shape
    if n <= K:
        protos = X.astype(np.float32)
        if n < K:
            protos = np.vstack([protos, np.zeros((K - n, d), np.float32)])
        return protos
    idx = rng.integers(n)
    centroids = [X[idx].astype(np.float32)]
    for _ in range(1, K):
        dists = np.full(n, np.inf, np.float32)
        for c in centroids:
            d2 = np.sum((X - c) ** 2, axis=1)
            dists = np.minimum(dists, d2)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroids.append(X[idx].astype(np.float32))
    centroids = np.array(centroids, np.float32)
    for _ in range(MAX_ITER):
        dists = np.zeros((n, K), np.float32)
        for k in range(K):
            dists[:, k] = np.sum((X - centroids[k]) ** 2, axis=1)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, np.int32)
        for i in range(n):
            k = labels[i]
            new_centroids[k] += X[i]
            counts[k] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
            else:
                new_centroids[k] = X[rng.integers(n)].astype(np.float32)
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C, d = card["classes"], card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    all_protos = []
    for c in range(C):
        Xc = X[y == c]
        all_protos.append(kmeans_class(Xc, K, rng))
    all_protos = np.array(all_protos, np.float32)
    MAGIC = 0x50524F54
    out = struct.pack("<4i", MAGIC, d, C, K)
    out += all_protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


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
    int d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || d != 64) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                const float *proto = protos + ((long)c * K + p) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = (float)xi[j] - proto[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```