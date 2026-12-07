```hypothesis
Prototype-based classifier (label-proto) that learns a small set of prototypes per class via k-means on z-scored training data. It captures non-linear boundaries better than a linear model while keeping inference fast (distance computations). Hyperparameter (prototypes per class) chosen on the tuning split. If dev accuracy does not exceed label-linear (0.9613) or instructions per item are not lower, the hypothesis fails.
```

```python
"""label-proto: prototype-based classifier with per-class k-means on z-scored data.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: seed 1, single thread. Chooses prototypes per class (1..5) on tuning split (last 20%),
then trains on all data. Exports: magic 0x50524F54, d, C, P; then P records of (uint8 class, float32 centroid[d]);
then float32 mean[d], std[d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
MAX_K = 5
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def zscore_fit(X):
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    return mu.astype(np.float32), sd.astype(np.float32)


def zscore_apply(X, mu, sd):
    return ((X.astype(np.float32) - mu) / sd).astype(np.float32)


def kmeans_pp_init(X, k, rng):
    n = X.shape[0]
    if n <= k:
        return X.copy()
    centroids = np.empty((k, X.shape[1]), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for i in range(1, k):
        d = np.sum((X - centroids[i-1])**2, axis=1)
        np.minimum(dist2, d, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    return centroids


def kmeans(X, k, rng):
    n, d = X.shape
    if n <= k:
        cents = X.copy()
        if n < k:
            cents = np.vstack([cents, rng.uniform(-1, 1, (k - n, d)).astype(np.float32)])
        return cents
    cents = kmeans_pp_init(X, k, rng)
    for _ in range(MAX_ITER):
        diff = X[:, None, :] - cents[None, :, :]
        dist2 = np.sum(diff**2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_cents[c] += X[i]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_cents[c] /= counts[c]
            else:
                new_cents[c] = X[rng.integers(n)]
        shift = np.max(np.sqrt(np.sum((new_cents - cents)**2, axis=1)))
        cents = new_cents
        if shift < TOL:
            break
    return cents


def evaluate(X, y, prototypes, proto_classes):
    n = X.shape[0]
    diff = X[:, None, :] - prototypes[None, :, :]
    dist2 = np.sum(diff**2, axis=2)
    nearest = np.argmin(dist2, axis=1)
    pred = proto_classes[nearest]
    return np.mean(pred == y)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)
    mu, sd = zscore_fit(X)
    Xz = zscore_apply(X, mu, sd)

    # split tuning (last 20%)
    split = int(0.8 * n)
    X_train, X_tune = Xz[:split], Xz[split:]
    y_train, y_tune = y[:split], y[split:]

    best_k, best_acc = 1, -1.0
    for k in range(1, MAX_K + 1):
        prototypes = []
        proto_classes = []
        for c in range(C):
            mask = (y_train == c)
            if not np.any(mask):
                continue
            class_rng = np.random.default_rng(SEED + c * 1000 + k * 100)
            cents = kmeans(X_train[mask], k, class_rng)
            prototypes.append(cents)
            proto_classes.extend([c] * len(cents))
        if not prototypes:
            continue
        prototypes = np.vstack(prototypes).astype(np.float32)
        proto_classes = np.array(proto_classes, dtype=np.int64)
        acc = evaluate(X_tune, y_tune, prototypes, proto_classes)
        if acc > best_acc:
            best_acc, best_k = acc, k

    # retrain on all data with best_k
    prototypes = []
    proto_classes = []
    for c in range(C):
        mask = (y == c)
        if not np.any(mask):
            continue
        class_rng = np.random.default_rng(SEED + c * 1000 + best_k * 100)
        cents = kmeans(Xz[mask], best_k, class_rng)
        prototypes.append(cents)
        proto_classes.extend([c] * len(cents))
    prototypes = np.vstack(prototypes).astype(np.float32)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    P = prototypes.shape[0]

    # write weights.bin
    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4i", magic, d, C, P)
    for i in range(P):
        out += struct.pack("<B", proto_classes[i])
        out += prototypes[i].tobytes()
    out += mu.tobytes()
    out += sd.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte class (nearest prototype). */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24;
    int C = wb[8] | wb[9] << 8 | wb[10] << 16 | (uint32_t)wb[11] << 24;
    int P = wb[12] | wb[13] << 8 | wb[14] << 16 | (uint32_t)wb[15] << 24;
    if (d <= 0 || C <= 0 || P <= 0) { fprintf(stderr, "bad weights dims\n"); return 3; }

    size_t proto_bytes = P * (1 + (size_t)d * 4);
    size_t mean_bytes = (size_t)d * 4;
    size_t std_bytes = (size_t)d * 4;
    if (nw != 16 + proto_bytes + mean_bytes + std_bytes) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }

    const unsigned char *p = wb + 16;
    float *prototypes = malloc(P * (size_t)d * sizeof(float));
    unsigned char *proto_classes = malloc(P);
    for (int i = 0; i < P; i++) {
        proto_classes[i] = p[0];
        p += 1;
        memcpy(prototypes + (size_t)i * d, p, d * sizeof(float));
        p += d * sizeof(float);
    }
    float *mean = malloc(d * sizeof(float));
    float *std = malloc(d * sizeof(float));
    memcpy(mean, p, mean_bytes); p += mean_bytes;
    memcpy(std, p, std_bytes);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xz = malloc(d * sizeof(float));
    float *dist2 = malloc(P * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            xz[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int proto = 0; proto < P; proto++) {
            const float *cent = prototypes + (size_t)proto * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xz[j] - cent[j];
                sum += diff * diff;
            }
            dist2[proto] = sum;
        }
        int best = 0;
        for (int proto = 1; proto < P; proto++) {
            if (dist2[proto] < dist2[best]) best = proto;
        }
        unsigned char out = proto_classes[best];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```