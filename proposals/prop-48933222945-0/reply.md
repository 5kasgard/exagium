```hypothesis
Prototype-based classifier (label-proto) with per-class k-means in z-scored space.
Each class is represented by K prototypes (tuned on last 20% of train); inference finds the nearest prototype
by squared Euclidean distance. Captures non-linear boundaries better than linear model while keeping
inference cost O(K*C*d) ~ few thousand FLOPs/item. Fails if dev accuracy ≤ label-linear (0.9613) or
CPU cost exceeds label-mlp16 (8685 Ir/item).
```

```python
"""label-proto: prototype classifier with per-class k-means on z-scored ordinal features.
train.py card.json train.in train.key weights.bin
Weights: magic 0x50524F54, d, C, K, float32 mean[d], std[d], proto[K*C][d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CANDIDATES = [1, 2, 3, 4, 5, 8, 10]
KMEANS_ITERS = 20
TUNE_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore(X, mean, std):
    return (X - mean) / std


def kmeans_class(Xc, K, rng):
    """Xc: (n, d) float32, returns (K, d) prototypes."""
    n, d = Xc.shape
    if n <= K:
        # pad by repeating
        idx = np.arange(n)
        idx = np.resize(idx, K)
        return Xc[idx].copy()
    # k-means++ init (deterministic via rng)
    centroids = np.empty((K, d), np.float32)
    idx = rng.integers(n)
    centroids[0] = Xc[idx]
    for k in range(1, K):
        dist2 = np.full(n, np.inf, np.float32)
        for j in range(k):
            d2 = np.sum((Xc - centroids[j]) ** 2, axis=1)
            dist2 = np.minimum(dist2, d2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[k] = Xc[idx]
    # Lloyd
    for _ in range(KMEANS_ITERS):
        # assign
        dists = np.empty((n, K), np.float32)
        for k in range(K):
            dists[:, k] = np.sum((Xc - centroids[k]) ** 2, axis=1)
        assign = np.argmin(dists, axis=1)
        # update
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, np.int32)
        for i in range(n):
            k = assign[i]
            new_centroids[k] += Xc[i]
            counts[k] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
            else:
                # reinit empty cluster
                new_centroids[k] = Xc[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # split tune (last 20%)
    n_tune = int(n * TUNE_FRAC)
    n_train = n - n_tune
    X_train, y_train = X[:n_train], y[:n_train]
    X_tune, y_tune = X[n_train:], y[n_train:]

    # compute mean/std on train
    Xf = X_train.astype(np.float32)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0
    X_train_z = (Xf - mean) / std
    X_tune_z = (X_tune.astype(np.float32) - mean) / std

    best_K, best_acc = 1, -1.0
    for K in K_CANDIDATES:
        # build prototypes per class
        protos = np.empty((K * C, d), np.float32)
        for c in range(C):
            Xc = X_train_z[y_train == c]
            protos[c * K:(c + 1) * K] = kmeans_class(Xc, K, rng)
        # evaluate on tune
        correct = 0
        for i in range(n_tune):
            x = X_tune_z[i]
            dist2 = np.sum((protos - x) ** 2, axis=1)
            pred = np.argmin(dist2) // K
            if pred == y_tune[i]:
                correct += 1
        acc = correct / n_tune
        if acc > best_acc:
            best_acc, best_K = acc, K

    # retrain on full train with best_K
    Xf_full = X.astype(np.float32)
    mean_full = Xf_full.mean(axis=0)
    std_full = Xf_full.std(axis=0)
    std_full[std_full == 0] = 1.0
    X_full_z = (Xf_full - mean_full) / std_full
    protos_full = np.empty((best_K * C, d), np.float32)
    for c in range(C):
        Xc = X_full_z[y == c]
        protos_full[c * best_K:(c + 1) * best_K] = kmeans_class(Xc, best_K, rng)

    # write weights
    out = struct.pack("<4i", 0x50524F54, d, C, best_K)
    out += mean_full.astype("<f4").tobytes()
    out += std_full.astype("<f4").tobytes()
    out += protos_full.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * weights: magic 0x50524F54, d, C, K, mean[d], std[d], proto[K*C][d] (all float32).
 * Each input record: d bytes. Output: 1 byte class index. */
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
    if (d <= 0 || C <= 0 || K <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long expected = 16L + (long)d * 4 * 2 + (long)K * C * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *proto = std + d;
    int P = K * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        float best_dist = 1e30f; int best_proto = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - pr[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_proto = p; }
        }
        unsigned char cls = best_proto / K;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```