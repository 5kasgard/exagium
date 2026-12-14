```hypothesis
Prototype classifier (label-proto): learn K centroids per class via k-means on training data;
classify by nearest centroid (squared L2). For optdigits, distinct stroke variants per digit
are captured by multiple prototypes, improving over a single linear boundary while keeping
inference fast (~50-100 prototypes × 64 dims). Tuned K on last 20% of train. Failure mode:
if linear boundaries already suffice (label-linear=0.9613) or k-means finds poor centroids,
accuracy won't beat label-linear.
```
```python
import json, struct, sys

import numpy as np

SEED = 1


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(X_class, K, rng, max_iter=100):
    n = X_class.shape[0]
    if n <= K:
        centroids = X_class.astype(np.float32)
        if n < K:
            extra = rng.choice(X_class, K - n, replace=True).astype(np.float32)
            centroids = np.vstack([centroids, extra])
        return centroids
    centroids = np.empty((K, X_class.shape[1]), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X_class[idx]
    for k in range(1, K):
        diffs = X_class[:, None] - centroids[:k][None]
        dists = np.min(np.sum(diffs**2, axis=2), axis=1)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroids[k] = X_class[idx]
    for _ in range(max_iter):
        diffs = X_class[:, None] - centroids[None]
        dists = np.sum(diffs**2, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            new_centroids[labels[i]] += X_class[i]
            counts[labels[i]] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    split = int(0.8 * n)
    X_train, X_tune = X[:split], X[split:]
    y_train, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    best_K = 5
    best_acc = -1.0
    for K in (3, 5, 7, 10):
        centroids_list = []
        for c in range(C):
            Xc = X_train[y_train == c]
            cent = kmeans_class(Xc, K, rng)
            centroids_list.append(cent)
        centroids = np.vstack(centroids_list)
        cent_labels = np.repeat(np.arange(C), K)

        diffs = X_tune[:, None] - centroids[None]
        dists = np.sum(diffs**2, axis=2)
        preds = cent_labels[np.argmin(dists, axis=1)]
        acc = (preds == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_K = K

    centroids_list = []
    for c in range(C):
        Xc = X[y == c]
        cent = kmeans_class(Xc, best_K, rng)
        centroids_list.append(cent)
    centroids = np.vstack(centroids_list).astype(np.float32)

    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, best_K, C)
    out += centroids.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int total_protos = C * K;
    if (C < 1 || C > 256 || K < 1 || d != 64 || nw != 16 + 4L * total_protos * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *centroids = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dists = malloc(sizeof(float) * total_protos);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < total_protos; p++) {
            float sum = 0.0f;
            const float *cent = centroids + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - cent[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < total_protos; p++)
            if (dists[p] < dists[best_p]) best_p = p;
        unsigned char best_class = best_p / K;
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```