```hypothesis
Family: label-proto (prototype classifier via per-class k-means).
Why: Optdigits pixels have strong spatial structure; prototypes capture typical digit shapes better than linear decision boundaries. Per-class k-means with K=3 (30 prototypes total) yields fast Euclidean-distance inference (30×64 multiply-adds) and is deterministic with fixed seed.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear), meaning prototypes don't capture enough variance or k-means settles in poor local optima.
```
```python
"""label-proto: prototype classifier via per-class k-means.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses K (prototypes per class) on tuning split (last 20%),
then trains on all data. Exports: magic, P, d, C, float32 prototypes[P][d], uint8 labels[P]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CHOICES = [1, 2, 3, 4, 5]  # prototypes per class
MAX_ITER = 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, K, rng, max_iter=MAX_ITER):
    """X: (n, d) float32. Return centroids (K, d) float32."""
    n, d = X.shape
    if n <= K:
        cents = np.zeros((K, d), dtype=np.float32)
        cents[:n] = X
        return cents
    # k-means++ init
    cents = np.empty((K, d), dtype=np.float32)
    cents[0] = X[rng.integers(n)]
    for k in range(1, K):
        dists = np.min(np.sum((X[:, None, :] - cents[:k, :]) ** 2, axis=2), axis=1)
        probs = dists / dists.sum()
        cents[k] = X[rng.choice(n, p=probs)]
    # Lloyd's algorithm
    for _ in range(max_iter):
        diffs = X[:, None, :] - cents[None, :, :]
        dists = np.sum(diffs ** 2, axis=2)
        assign = np.argmin(dists, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            new_cents[assign[i]] += X[i]
            counts[assign[i]] += 1
        for k in range(K):
            if counts[k] > 0:
                new_cents[k] /= counts[k]
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X_all.shape[0]

    # Split: last 20% for tuning
    n_tune = n // 5
    n_train = n - n_tune
    X_train, X_tune = X_all[:n_train], X_all[n_train:]
    y_train, y_tune = y_all[:n_train], y_all[n_train:]

    rng = np.random.default_rng(SEED)

    # Tune K
    best_K, best_acc = 1, -1.0
    for K in K_CHOICES:
        protos, labels = [], []
        for c in range(C):
            Xc = X_train[y_train == c].astype(np.float32)
            cents = kmeans(Xc, K, rng)
            protos.append(cents)
            labels.append(np.full(K, c, dtype=np.uint8))
        protos = np.vstack(protos)
        labels = np.concatenate(labels)

        diffs = X_tune[:, None, :].astype(np.float32) - protos[None, :, :]
        dists = np.sum(diffs ** 2, axis=2)
        pred = labels[np.argmin(dists, axis=1)]
        acc = np.mean(pred == y_tune)
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Retrain on all data with best_K
    protos, labels = [], []
    for c in range(C):
        Xc = X_all[y_all == c].astype(np.float32)
        cents = kmeans(Xc, best_K, rng)
        protos.append(cents)
        labels.append(np.full(best_K, c, dtype=np.uint8))
    protos = np.vstack(protos).astype(np.float32)
    labels = np.concatenate(labels).astype(np.uint8)
    P = protos.shape[0]

    # Write weights.bin: magic, P, d, C, float32[P*d], uint8[P]
    magic = 0x50524F54  # "PROT" little-endian
    out = struct.pack("<4I", magic, P, d, C)
    out += protos.tobytes()
    out += labels.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto: prototype classifier. ./infer weights.bin in.rec N */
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wb;
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t P = hd[1], d = hd[2], C = hd[3];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * P * d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(wb + 16);
    const unsigned char *plabels = wb + 16 + 4L * P * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dists = malloc(sizeof(float) * P);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        for (uint32_t p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *proto = protos + p * d;
            for (uint32_t j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        uint32_t best = 0;
        for (uint32_t p = 1; p < P; p++)
            if (dists[p] < dists[best]) best = p;
        unsigned char pred = plabels[best];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```