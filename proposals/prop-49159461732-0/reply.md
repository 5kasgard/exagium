```hypothesis
Prototype-based classifier (k-means per class) with 1–5 prototypes per class, chosen on the tuning split.
The 8×8 digit space is highly non-linear but low-dimensional; a small set of class centroids captures
non-linear boundaries better than a linear model while keeping inference extremely fast (distance to ≤50
prototypes). If it fails to beat label-linear, the task may require finer-grained discrimination than
prototype averaging provides, or the ordinal z-scoring may discard useful pixel-intensity structure.
```
```python
"""Prototype family for label tasks with fixed-size byte items.
train.py: python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy only.
Exports: magic 0x50524F54 ('PROT'), d, P, C; float32 mean[d], std[d], proto[C*P][d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
P_CANDIDATES = (1, 2, 3, 4, 5)
KMEANS_MAX_ITER = 100
KMEANS_TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_plusplus_init(X, k, rng):
    """X: (n, d), return (k, d) centroids."""
    n, d = X.shape
    centroids = np.empty((k, d), dtype=np.float32)
    idx = rng.randint(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None, :] - centroids[:i]) ** 2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    return centroids


def kmeans(X, k, rng, max_iter=KMEANS_MAX_ITER, tol=KMEANS_TOL):
    centroids = kmeans_plusplus_init(X, k, rng)
    for _ in range(max_iter):
        dist2 = np.sum((X[:, None, :] - centroids) ** 2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centroids = np.array([X[labels == j].mean(axis=0) if np.any(labels == j) else centroids[j]
                                  for j in range(k)], dtype=np.float32)
        if np.max(np.abs(new_centroids - centroids)) < tol:
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    idx = np.arange(n)
    train_idx, tune_idx = idx[:split], idx[split:]
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]

    # normalize on training split
    mu = X_train.mean(axis=0).astype(np.float32)
    sigma = X_train.std(axis=0).astype(np.float32)
    sigma[sigma == 0] = 1.0
    X_train_norm = (X_train - mu) / sigma
    X_tune_norm = (X_tune - mu) / sigma

    rng = np.random.RandomState(SEED)

    best_P, best_acc = 1, -1.0
    for P in P_CANDIDATES:
        # train prototypes per class on training split
        protos = np.zeros((C * P, d), dtype=np.float32)
        for c in range(C):
            Xc = X_train_norm[y_train == c]
            if len(Xc) == 0:
                continue
            # deterministic per-class seed
            class_rng = np.random.RandomState(SEED + c + 1000 * P)
            protos[c * P:(c + 1) * P] = kmeans(Xc, P, class_rng)

        # evaluate on tuning split
        dist2 = np.sum((X_tune_norm[:, None, :] - protos) ** 2, axis=2)  # (n_tune, C*P)
        nearest = np.argmin(dist2, axis=1)
        pred = nearest // P
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc, best_P = acc, P

    # retrain on full data with best_P
    mu_full = X.mean(axis=0).astype(np.float32)
    sigma_full = X.std(axis=0).astype(np.float32)
    sigma_full[sigma_full == 0] = 1.0
    X_full_norm = (X - mu_full) / sigma_full

    protos_full = np.zeros((C * best_P, d), dtype=np.float32)
    for c in range(C):
        Xc = X_full_norm[y == c]
        if len(Xc) == 0:
            continue
        class_rng = np.random.RandomState(SEED + c + 1000 * best_P)
        protos_full[c * best_P:(c + 1) * best_P] = kmeans(Xc, best_P, class_rng)

    # write weights
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, best_P, C)
    out += mu_full.astype("<f4").tobytes()
    out += sigma_full.astype("<f4").tobytes()
    out += protos_full.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Prototype family inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index. */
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad header\n"); return 3; }
    long proto_count = (long)C * P;
    long expected = 16 + 4L * d * 2 + 4L * proto_count * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *dist2 = malloc(sizeof(float) * proto_count);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = (xi[j] - mean[j]) / std[j];
        for (long p = 0; p < proto_count; p++) {
            float sum = 0.0f;
            const float *pr = proto + p * d;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - pr[j];
                sum += diff * diff;
            }
            dist2[p] = sum;
        }
        long best = 0;
        for (long p = 1; p < proto_count; p++)
            if (dist2[p] < dist2[best]) best = p;
        unsigned char cls = (unsigned char)(best / P);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```