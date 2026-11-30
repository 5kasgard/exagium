```hypothesis
Propose label-proto: a prototype-based classifier that learns P prototypes per class via k-means on the training data. On optdigits, digit classes form compact clusters in the 64-dimensional pixel space, so a few prototypes per class should capture the structure better than a single linear separator. The model is extremely fast at inference (only P*C*d multiply-adds per item) and trains in seconds. We expect dev accuracy > 0.9613 (label-linear) with similar or lower CPU cost. If dev accuracy ≤ 0.9613 or inference cost exceeds label-linear, the hypothesis fails.
```

```python
"""label-proto: prototype classifier (k-means per class) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format: magic 0x50524F54, d, C, P; then float32[P*C][d] prototypes."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_P = 5          # max prototypes per class to try
KMEANS_ITERS = 20  # Lloyd iterations

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(X_class, P, rng):
    """Return P prototypes for one class via k-means++ initialization."""
    n = X_class.shape[0]
    if n <= P:
        # pad by duplicating first sample
        protos = X_class[:P].copy()
        if n < P:
            protos[n:] = X_class[0]
        return protos
    # k-means++ init
    idx = rng.integers(n)
    centroids = [X_class[idx].copy()]
    for _ in range(1, P):
        dists = np.min(np.sum((X_class[:, None] - np.array(centroids))**2, axis=2), axis=1)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroids.append(X_class[idx].copy())
    centroids = np.array(centroids, dtype=np.float32)
    # Lloyd
    for _ in range(KMEANS_ITERS):
        # assign
        diff = X_class[:, None] - centroids[None]  # (n, P, d)
        dists = np.sum(diff**2, axis=2)
        assign = np.argmin(dists, axis=1)
        # update
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(P, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centroids[c] += X_class[i]
            counts[c] += 1
        for c in range(P):
            if counts[c] > 0:
                centroids[c] = new_centroids[c] / counts[c]
            else:
                # reinitialize empty cluster to a random point
                centroids[c] = X_class[rng.integers(n)]
    return centroids

def train_prototypes(X, y, C, P, rng):
    """Train P prototypes per class on data X (n,d), y (n). Returns (P*C, d) array."""
    d = X.shape[1]
    all_protos = np.zeros((P * C, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c]
        protos = kmeans_class(Xc, P, rng)
        all_protos[c * P:(c + 1) * P] = protos
    return all_protos

def accuracy(X, y, protos, P, C):
    """Compute accuracy on given data."""
    n = X.shape[0]
    # compute distances to all prototypes
    diff = X[:, None] - protos[None]  # (n, P*C, d)
    dists = np.sum(diff**2, axis=2)   # (n, P*C)
    # assign each prototype to its class
    proto_class = np.repeat(np.arange(C), P)
    pred_class = proto_class[np.argmin(dists, axis=1)]
    return np.mean(pred_class == y)

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_tune, y_tune = X[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_P = 1
    best_acc = -1.0
    for P in range(1, MAX_P + 1):
        rng_p = np.random.default_rng(SEED + P)  # independent seed per P
        protos = train_prototypes(X_train, y_train, C, P, rng_p)
        acc = accuracy(X_tune, y_tune, protos, P, C)
        if acc > best_acc:
            best_acc = acc
            best_P = P

    # retrain on all data with best_P
    rng_final = np.random.default_rng(SEED + 100 + best_P)
    final_protos = train_prototypes(X, y, C, best_P, rng_final)

    # write weights
    magic = 0x50524F54  # 'PROT'
    header = struct.pack("<4i", magic, d, C, best_P)
    proto_bytes = final_protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + proto_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index).
 * Weights: magic 0x50524F54, d, C, P; then float32[P*C][d] prototypes. */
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
    int d = hd[1], C = hd[2], P = hd[3];
    if (d <= 0 || C <= 0 || P <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * (long)P * C * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);  // [P*C][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * P * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // compute squared Euclidean distance to each prototype
        for (int pc = 0; pc < P * C; pc++) {
            const float *p = protos + (long)pc * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - p[j];
                sum += diff * diff;
            }
            dist[pc] = sum;
        }
        // find prototype with minimum distance
        int best_pc = 0;
        for (int pc = 1; pc < P * C; pc++) {
            if (dist[pc] < dist[best_pc]) best_pc = pc;
        }
        unsigned char best_class = (unsigned char)(best_pc / P);
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```