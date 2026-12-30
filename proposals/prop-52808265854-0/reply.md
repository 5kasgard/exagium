```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means). Why: optdigits has 8x8 ordinal pixels (0-16) where class-conditional densities are multi-modal; a small set of prototypes per class (4-8) captures modes better than a linear boundary, is faster than k-NN (fixed 40-80 prototypes vs 2867 training points), and avoids tree/MLP overhead. Failure signal: dev accuracy < 0.975 (below label-linear), meaning pixel-space prototypes are insufficient without learned metric or feature extraction.
```

```python
"""label-proto: prototype-based classifier with per-class k-means.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, numpy+stdlib only.
Tunes prototypes-per-class P on last 20% of train.in, then retrains on all."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_KMEANS_ITER = 100
P_CANDIDATES = [1, 2, 3, 4, 5, 6, 8, 10]  # prototypes per class to try


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(Xc, P, rng):
    """K-means++ init + Lloyd's algorithm for one class. Returns (P, d) float32 centroids."""
    n, d = Xc.shape
    if n <= P:
        # pad with duplicates if fewer samples than prototypes
        centroids = Xc.astype(np.float32)
        if n < P:
            extra = rng.choice(n, P - n, replace=True)
            centroids = np.vstack([centroids, Xc[extra].astype(np.float32)])
        return centroids[:P]
    # k-means++ initialization
    centroids = np.empty((P, d), np.float32)
    idx = rng.integers(n)
    centroids[0] = Xc[idx].astype(np.float32)
    for p in range(1, P):
        # compute squared distances to nearest centroid
        diff = Xc.astype(np.float32)[:, None, :] - centroids[:p][None, :, :]
        dist2 = (diff * diff).sum(axis=2).min(axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[p] = Xc[idx].astype(np.float32)
    # Lloyd's iterations
    Xc_f = Xc.astype(np.float32)
    for _ in range(MAX_KMEANS_ITER):
        # assign
        diff = Xc_f[:, None, :] - centroids[None, :, :]
        dist2 = (diff * diff).sum(axis=2)
        assign = dist2.argmin(axis=1)
        # update
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(P, np.int32)
        for i in range(n):
            a = assign[i]
            new_centroids[a] += Xc_f[i]
            counts[a] += 1
        for p in range(P):
            if counts[p] > 0:
                new_centroids[p] /= counts[p]
            else:
                # reinitialize empty cluster to random point
                new_centroids[p] = Xc_f[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids


def predict_proto(X, protos, proto_class):
    """X: (n, d), protos: (n_proto, d), proto_class: (n_proto,) -> predicted classes (n,)"""
    # squared Euclidean distance to all prototypes
    diff = X[:, None, :] - protos[None, :, :]  # (n, n_proto, d)
    dist2 = (diff * diff).sum(axis=2)         # (n, n_proto)
    nearest = dist2.argmin(axis=1)
    return proto_class[nearest]


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # split: last 20% for tuning
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    rng = np.random.default_rng(SEED)

    best_P, best_acc = 1, -1.0
    for P in P_CANDIDATES:
        # train prototypes on training split
        protos_list = []
        proto_class_list = []
        for c in range(C):
            Xc = X_train[y_train == c]
            centroids = kmeans_class(Xc, P, rng)
            protos_list.append(centroids)
            proto_class_list.append(np.full(P, c, dtype=np.int64))
        protos = np.vstack(protos_list).astype(np.float32)      # (C*P, d)
        proto_class = np.concatenate(proto_class_list)          # (C*P,)

        # evaluate on validation split
        y_pred = predict_proto(X_val.astype(np.float32), protos, proto_class)
        acc = (y_pred == y_val).mean()
        if acc > best_acc:
            best_acc, best_P = acc, P

    # retrain on all data with best_P
    protos_list = []
    proto_class_list = []
    for c in range(C):
        Xc = X[y == c]
        centroids = kmeans_class(Xc, best_P, rng)
        protos_list.append(centroids)
        proto_class_list.append(np.full(best_P, c, dtype=np.int64))
    protos = np.vstack(protos_list).astype(np.float32)          # (C*best_P, d)
    proto_class = np.concatenate(proto_class_list)              # (C*best_P,)

    # write weights: magic, C, P, d, then protos (C*P*d float32), then proto_class (C*P uint8)
    n_proto = C * best_P
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4I", magic, C, best_P, d)
    out += protos.tobytes()  # little-endian float32
    out += proto_class.astype(np.uint8).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Weights format: uint32 magic=0x50524F54, C, P, d; float32 protos[C*P][d]; uint8 proto_class[C*P].
 * Each input record is d bytes; output is one byte class of nearest prototype (L2). */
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
    uint32_t C = hd[1], P = hd[2], d = hd[3];
    uint32_t n_proto = C * P;
    long expected = 16L + (long)n_proto * d * 4 + (long)n_proto;
    if (C == 0 || C > 256 || P == 0 || d == 0 || nw != expected) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)protos + (long)n_proto * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist2 = malloc(sizeof(float) * n_proto);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }

        // compute squared L2 distance to all prototypes
        for (uint32_t p = 0; p < n_proto; p++) {
            float sum = 0.0f;
            const float *proto = protos + (long)p * d;
            for (uint32_t j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                sum += diff * diff;
            }
            dist2[p] = sum;
        }
        // find nearest
        uint32_t best_p = 0;
        for (uint32_t p = 1; p < n_proto; p++)
            if (dist2[p] < dist2[best_p]) best_p = p;
        unsigned char pred = proto_class[best_p];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```