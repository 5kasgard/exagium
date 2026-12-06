```hypothesis
Family: label-proto (prototype-based classifier via per-class k-means).
Why: Optdigits has 10 classes with multiple writing styles per digit; a few prototypes per class capture non-linear boundaries better than a linear model while keeping inference extremely cheap (only 64-D squared L2 distances to ~30-50 prototypes). Tuning prototypes-per-class on the held-out 20% selects the right capacity.
Failure signal: Dev accuracy ≤ label-linear (0.9613) or inference cost ≥ label-linear would show prototypes don't help here.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
N_PROTO_CANDIDATES = [1, 2, 3, 4, 5]
MAX_ITER = 50
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_per_class(X, y, n_classes, n_proto, rng):
    n_features = X.shape[1]
    protos = np.zeros((n_classes, n_proto, n_features), dtype=np.float32)
    for c in range(n_classes):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            continue
        if len(Xc) <= n_proto:
            protos[c, :len(Xc)] = Xc
            for i in range(len(Xc), n_proto):
                protos[c, i] = Xc[i % len(Xc)]
            continue
        centroids = np.zeros((n_proto, n_features), dtype=np.float32)
        idx = rng.integers(len(Xc))
        centroids[0] = Xc[idx]
        for i in range(1, n_proto):
            dists = np.min(np.sum((Xc[:, None] - centroids[:i])**2, axis=2), axis=1)
            probs = dists / dists.sum()
            idx = rng.choice(len(Xc), p=probs)
            centroids[i] = Xc[idx]
        for _ in range(MAX_ITER):
            dists = np.sum((Xc[:, None] - centroids)**2, axis=2)
            labels = np.argmin(dists, axis=1)
            new_centroids = np.zeros_like(centroids)
            counts = np.zeros(n_proto, dtype=np.int32)
            for j in range(len(Xc)):
                new_centroids[labels[j]] += Xc[j]
                counts[labels[j]] += 1
            for k in range(n_proto):
                if counts[k] > 0:
                    new_centroids[k] /= counts[k]
                else:
                    new_centroids[k] = Xc[rng.integers(len(Xc))]
            if np.max(np.abs(new_centroids - centroids)) < TOL:
                centroids = new_centroids
                break
            centroids = new_centroids
        protos[c] = centroids
    return protos


def evaluate(X, y, protos):
    n_classes, n_proto, n_features = protos.shape
    correct = 0
    for i in range(len(X)):
        xi = X[i].astype(np.float32)
        best_dist = float('inf')
        best_class = 0
        for c in range(n_classes):
            for p in range(n_proto):
                dist = np.sum((xi - protos[c, p])**2)
                if dist < best_dist:
                    best_dist = dist
                    best_class = c
        if best_class == y[i]:
            correct += 1
    return correct / len(X)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n_classes = card["classes"]
    n_features = card["input"]["bytes"]
    n = len(X)

    tune_size = n // 5
    train_size = n - tune_size
    X_train, y_train = X[:train_size], y[:train_size]
    X_tune, y_tune = X[train_size:], y[train_size:]

    rng = np.random.default_rng(SEED)
    best_acc = -1.0
    best_n_proto = 1

    for n_proto in N_PROTO_CANDIDATES:
        protos = kmeans_per_class(X_train, y_train, n_classes, n_proto, rng)
        acc = evaluate(X_tune, y_tune, protos)
        if acc > best_acc:
            best_acc = acc
            best_n_proto = n_proto

    rng = np.random.default_rng(SEED)
    final_protos = kmeans_per_class(X, y, n_classes, best_n_proto, rng)

    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4I", magic, best_n_proto, n_classes, n_features)
    out += final_protos.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t n_proto = hd[1], n_classes = hd[2], n_features = hd[3];
    if (n_classes < 1 || n_classes > 256 || n_features != 64 || n_proto < 1 || n_proto > 10) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    size_t expected = 16 + (size_t)n_classes * n_proto * n_features * sizeof(float);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best_class;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != n_features) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, n_features); return 3; }

        float best_dist = 1e30f;
        best_class = 0;

        for (uint32_t c = 0; c < n_classes; c++) {
            for (uint32_t p = 0; p < n_proto; p++) {
                const float *proto = protos + ((c * n_proto + p) * n_features);
                float dist = 0.0f;
                for (uint32_t j = 0; j < n_features; j++) {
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