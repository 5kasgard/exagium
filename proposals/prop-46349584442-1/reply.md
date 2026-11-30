```hypothesis
Propose label-proto: a prototype classifier that learns P centroids per class via k-means on z-scored pixels.
Optdigits digits form tight clusters in 64-D pixel space; prototypes capture non-linear boundaries with minimal inference cost (only distance computations). 
If dev accuracy is below 0.9613 (label-linear), the family fails to beat the linear baseline.
```

```python
"""label-proto: prototype classifier with per-class k-means on standardized features.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses P on last 20% of train, then trains on all.
Weights format: magic 0x50524F54, int32 d,P,C; float32 mean[d], std[d], proto[C*P*d]."""
import json, math, struct, sys
import numpy as np

SEED = 1
KMEANS_ITER = 20
P_CANDIDATES = [1, 2, 3, 4, 5, 6, 7, 8, 9, 10]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(X, P, rng):
    """X: (n, d) float32, returns (P, d) centroids."""
    n, d = X.shape
    if n <= P:
        centroids = X[:P].copy()
        if n < P:
            centroids = np.vstack([centroids, rng.uniform(-1, 1, (P - n, d)).astype(np.float32)])
        return centroids
    idx = rng.choice(n, P, replace=False)
    centroids = X[idx].copy()
    for _ in range(KMEANS_ITER):
        dists = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
        assign = dists.argmin(axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(P, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for c in range(P):
            if counts[c] > 0:
                new_centroids[c] /= counts[c]
            else:
                new_centroids[c] = rng.uniform(-1, 1, d).astype(np.float32)
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids


def evaluate(X, y, centroids, classes):
    """X: (n, d) standardized, centroids: (C*P, d), classes: (C*P,) class labels."""
    n = X.shape[0]
    dists = ((X[:, None, :] - centroids[None, :, :]) ** 2).sum(axis=2)
    pred = classes[dists.argmin(axis=1)]
    return (pred == y).mean()


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Split for tuning: last 20%
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Standardize on training part
    mean = X_train.mean(axis=0).astype(np.float32)
    std = X_train.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z_train = (X_train.astype(np.float32) - mean) / std
    Z_val = (X_val.astype(np.float32) - mean) / std

    best_P, best_acc = 1, -1.0
    for P in P_CANDIDATES:
        centroids_list = []
        classes_list = []
        for c in range(C):
            Xc = Z_train[y_train == c]
            if len(Xc) == 0:
                cent = rng.uniform(-1, 1, (P, d)).astype(np.float32)
            else:
                cent = kmeans_class(Xc, P, rng)
            centroids_list.append(cent)
            classes_list.append(np.full(P, c, dtype=np.int64))
        centroids = np.vstack(centroids_list)
        classes = np.concatenate(classes_list)
        acc = evaluate(Z_val, y_val, centroids, classes)
        if acc > best_acc:
            best_acc, best_P = acc, P

    # Retrain on all data with best_P
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    Z_all = (X.astype(np.float32) - mean_all) / std_all
    centroids_list = []
    for c in range(C):
        Xc = Z_all[y == c]
        if len(Xc) == 0:
            cent = rng.uniform(-1, 1, (best_P, d)).astype(np.float32)
        else:
            cent = kmeans_class(Xc, best_P, rng)
        centroids_list.append(cent)
    centroids = np.vstack(centroids_list)  # (C*P, d)

    # Write weights.bin
    magic = 0x50524F54  # 'PROT'
    header = struct.pack("<4i", magic, d, best_P, C)
    body = mean_all.astype("<f4").tobytes() + std_all.astype("<f4").tobytes() + centroids.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index.
 * Weights: magic 0x50524F54, int32 d,P,C; float32 mean[d], std[d], proto[C*P*d] */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 16 + 8L * d + 4L * C * P * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *proto = std + d;  // size C*P*d

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                const float *cent = proto + ((long)c * P + p) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = z[j] - cent[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) { best_dist = dist; best_class = (unsigned char)c; }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```