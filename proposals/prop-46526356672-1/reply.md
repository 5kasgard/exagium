```hypothesis
Family: label-proto (prototype-based classifier). Learns 2–6 prototypes per digit class via k-means on z-scored pixels; inference is nearest-prototype search. Exploits 2D stroke structure better than linear model; 40 prototypes × 64 dims = 2560 ops/item, far cheaper than MLP. If dev accuracy ≤ 0.965, the approach fails to beat label-linear.
```
```python
"""label-proto: Prototype classifier for optdigits. Learns k prototypes per class via k-means on z-scored features.
Chooses k on tuning split (last 20%), then trains on all data. Weights: magic, d, n_proto, C, mean[d], std[d], proto[n_proto][d], proto_class[n_proto]."""
import json, math, struct, sys

import numpy as np

SEED = 12345
K_CANDIDATES = [2, 3, 4, 5, 6]
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(data, k, rng):
    """data: (n, d), returns (k, d) centroids."""
    n, d = data.shape
    if n <= k:
        centroids = np.zeros((k, d), dtype=np.float32)
        centroids[:n] = data
        return centroids
    # k-means++ initialization
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = data[idx]
    for i in range(1, k):
        dist2 = np.full(n, np.inf, dtype=np.float32)
        for j in range(i):
            diff = data - centroids[j]
            d2 = np.sum(diff * diff, axis=1)
            np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = data[idx]
    # Lloyd's algorithm
    for _ in range(MAX_ITER):
        dists = np.zeros((n, k), dtype=np.float32)
        for j in range(k):
            diff = data - centroids[j]
            dists[:, j] = np.sum(diff * diff, axis=1)
        labels = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(k):
            mask = (labels == j)
            if np.any(mask):
                new_centroids[j] = data[mask].mean(axis=0)
                counts[j] = mask.sum()
            else:
                new_centroids[j] = data[rng.integers(n)]
                counts[j] = 1
        shift = np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1)).max()
        centroids = new_centroids
        if shift < TOL:
            break
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    split = int(0.8 * n)
    idx_train = np.arange(split)
    idx_tune = np.arange(split, n)

    X_train_all = X[idx_train].astype(np.float32)
    y_train_all = y[idx_train]
    X_tune = X[idx_tune].astype(np.float32)
    y_tune = y[idx_tune]

    best_k = K_CANDIDATES[0]
    best_acc = -1.0

    for k in K_CANDIDATES:
        mean = X_train_all.mean(axis=0)
        std = X_train_all.std(axis=0)
        std[std == 0] = 1.0
        Z_train = (X_train_all - mean) / std
        Z_tune = (X_tune - mean) / std

        prototypes = []
        proto_classes = []
        for c in range(C):
            class_data = Z_train[y_train_all == c]
            if len(class_data) == 0:
                continue
            rng = np.random.default_rng(SEED + k * 10 + c)
            cents = kmeans_class(class_data, k, rng)
            prototypes.append(cents)
            proto_classes.extend([c] * k)
        prototypes = np.vstack(prototypes).astype(np.float32)
        proto_classes = np.array(proto_classes, dtype=np.uint8)

        n_tune = Z_tune.shape[0]
        n_proto = prototypes.shape[0]
        correct = 0
        for i in range(n_tune):
            z = Z_tune[i]
            diff = prototypes - z
            dist2 = np.sum(diff * diff, axis=1)
            best_idx = np.argmin(dist2)
            pred = proto_classes[best_idx]
            if pred == y_tune[i]:
                correct += 1
        acc = correct / n_tune
        if acc > best_acc:
            best_acc = acc
            best_k = k

    # Retrain on all data with best_k
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = (X.astype(np.float32) - mean) / std

    prototypes = []
    proto_classes = []
    for c in range(C):
        class_data = Z[y == c]
        rng = np.random.default_rng(SEED + best_k * 10 + c)
        cents = kmeans_class(class_data, best_k, rng)
        prototypes.append(cents)
        proto_classes.extend([c] * best_k)
    prototypes = np.vstack(prototypes).astype(np.float32)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    n_proto = prototypes.shape[0]

    out = struct.pack("<4i", 0x544F5250, d, n_proto, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    out += proto_classes.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto: nearest prototype classifier. ./infer weights.bin in.rec N */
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
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x544F5250) { fprintf(stderr, "bad weights: magic\n"); return 3; }
    int d = hd[1];
    int n_proto = hd[2];
    int C = hd[3];
    if (d <= 0 || n_proto <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights: dims\n"); return 3; }

    long expected = 16 + 4L * d + 4L * d + 4L * n_proto * d + n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights: size %ld != %ld\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 16);
    float *std = mean + d;
    float *proto = std + d;
    unsigned char *proto_class = (unsigned char *)(proto + (long)n_proto * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zbuf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            zbuf[j] = (xi[j] - mean[j]) / std[j];
        }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < n_proto; p++) {
            float dist = 0.0f;
            const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = zbuf[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_class[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```