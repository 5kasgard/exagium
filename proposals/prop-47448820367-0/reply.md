```hypothesis
Family: label-proto (prototype classifier with k-means centroids per class).
Why: Optdigits has distinct multi-modal digit shapes (writing styles); a few prototypes per class capture this well with fast 1-NN inference. Beats linear by modeling non-linear boundaries via Voronoi cells.
Failure: If accuracy < 0.965 or instructions/item > 10000, the family doesn't improve cost/accuracy over label-linear.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
CANDIDATE_M = [2, 3, 4, 5, 6, 8, 10]
KM_MAX_ITER = 100
KM_TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng, max_iter=KM_MAX_ITER, tol=KM_TOL):
    n, d = X.shape
    if n <= k:
        return X.astype(np.float32)
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        diffs = X[:, None, :] - centroids[:i][None, :, :]
        dists = np.sum(diffs * diffs, axis=2)
        min_dists = np.min(dists, axis=1)
        if min_dists.sum() == 0:
            idx = rng.integers(n)
        else:
            probs = min_dists / min_dists.sum()
            idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(max_iter):
        diffs = X[:, None, :] - centroids[None, :, :]
        dists = np.sum(diffs * diffs, axis=2)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(n):
            c = labels[j]
            new_centroids[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_centroids[c] /= counts[c]
        shift = np.max(np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1)))
        centroids = new_centroids
        if shift < tol:
            break
    return centroids


def evaluate(X, y, centroids, proto_classes):
    correct = 0
    for xi, yi in zip(X, y):
        diffs = centroids - xi
        dists = np.sum(diffs * diffs, axis=1)
        pred = proto_classes[np.argmin(dists)]
        if pred == yi:
            correct += 1
    return correct / len(X)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X)
    split = int(0.8 * n)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    rng = np.random.default_rng(SEED)
    best_M = CANDIDATE_M[0]
    best_acc = -1.0
    for M in CANDIDATE_M:
        centroids_list = []
        proto_classes_list = []
        for c in range(C):
            Xc = X_tr[y_tr == c].astype(np.float32)
            if len(Xc) == 0:
                continue
            k = min(M, len(Xc))
            cents = kmeans(Xc, k, rng)
            if k < M:
                pad = np.tile(cents[-1:], (M - k, 1))
                cents = np.vstack([cents, pad])
            centroids_list.append(cents)
            proto_classes_list.append(np.full(M, c, dtype=np.int32))
        centroids = np.vstack(centroids_list)
        proto_classes = np.concatenate(proto_classes_list)
        acc = evaluate(X_tune.astype(np.float32), y_tune, centroids, proto_classes)
        if acc > best_acc:
            best_acc = acc
            best_M = M

    centroids_list = []
    proto_classes_list = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        k = min(best_M, len(Xc))
        cents = kmeans(Xc, k, rng)
        if k < best_M:
            pad = np.tile(cents[-1:], (best_M - k, 1))
            cents = np.vstack([cents, pad])
        centroids_list.append(cents)
        proto_classes_list.append(np.full(best_M, c, dtype=np.int32))
    centroids = np.vstack(centroids_list)
    proto_classes = np.concatenate(proto_classes_list)
    total_protos = C * best_M

    magic = 0x544F5250
    out = struct.pack("<4i", magic, d, C, best_M)
    out += centroids.astype("<f4").tobytes()
    out += proto_classes.astype("<i4").tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], M = hd[3];
    int total_protos = C * M;
    long expected = 16 + (long)total_protos * d * 4 + (long)total_protos * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *centroids = (const float *)(hd + 4);
    const int32_t *proto_classes = (const int32_t *)(centroids + (long)total_protos * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xi_float = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xi_float[j] = (float)xi[j];

        float best_dist = 1e30f;
        int best_class = 0;
        for (int p = 0; p < total_protos; p++) {
            const float *cent = centroids + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xi_float[j] - cent[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_classes[p];
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```