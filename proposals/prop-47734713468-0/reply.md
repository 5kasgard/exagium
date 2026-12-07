```hypothesis
Family: label-proto (per-class k-means prototypes). On 8x8 digits, a few prototypes per class capture stroke variations better than a linear model. Inference is a simple nearest-neighbor search over 30 prototypes (3 per class × 10 classes) in z-scored pixel space — ~2k FLOPs, faster than MLP. If dev accuracy ≤ 0.9613, the manifold needs more prototypes or metric learning.
```
```python
import json, struct, sys

import numpy as np

SEED = 1
K = 3
KMEANS_ITER = 20


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    X_norm = (X - mu) / sd

    rng = np.random.default_rng(SEED)
    prototypes = np.zeros((C * K, d), dtype=np.float32)

    for c in range(C):
        mask = (y == c)
        Xc = X_norm[mask]
        nc = Xc.shape[0]
        if nc == 0:
            continue
        centroids = np.zeros((K, d), dtype=np.float32)
        centroids[0] = Xc.mean(axis=0)
        for k in range(1, K):
            dists = np.min(np.sum((Xc[:, None, :] - centroids[:k]) ** 2, axis=2), axis=1)
            probs = dists / dists.sum()
            idx = rng.choice(nc, p=probs)
            centroids[k] = Xc[idx]
        for _ in range(KMEANS_ITER):
            dists = np.sum((Xc[:, None, :] - centroids) ** 2, axis=2)
            assign = np.argmin(dists, axis=1)
            new_centroids = np.zeros_like(centroids)
            counts = np.zeros(K, dtype=np.int32)
            for i in range(nc):
                k = assign[i]
                new_centroids[k] += Xc[i]
                counts[k] += 1
            for k in range(K):
                if counts[k] > 0:
                    centroids[k] = new_centroids[k] / counts[k]
                else:
                    centroids[k] = Xc[rng.integers(nc)]
        prototypes[c * K:(c + 1) * K] = centroids

    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, K, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K <= 0 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *mu = (const float *)(hd + 4);
    const float *sd = mu + d;
    const float *proto = sd + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mu[j]) / sd[j];
        float best_dist = 1e30f;
        int best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *p = proto + (c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = xnorm[j] - p[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = c;
                }
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```