```hypothesis
Family: label-proto (prototype-based nearest-centroid classifier). Each class is represented by K prototypes learned via k-means; classification is by nearest prototype (Euclidean distance). This captures non-linear boundaries with few parameters. On optdigits, pixel intensities are ordinal and spatially structured, so prototypes can model stroke variations. If dev accuracy does not exceed label-linear (0.9613) or cost per item exceeds label-mlp16 (~8700 Ir/item), the hypothesis fails.
```

```python
"""label-proto: prototype-based nearest-centroid classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses K (prototypes per class) on tuning split (last 20%),
then trains on all data. Weights: magic 0x50524F54, C, K, d, then C*K*d float32 prototypes."""
import json, struct, sys

import numpy as np

SEED = 1
MAX_ITER = 100
K_CANDIDATES = range(1, 11)  # 1..10 prototypes per class


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(X, K, seed):
    """X: (n, d) float32. Returns (K, d) float32 centroids."""
    rng = np.random.default_rng(seed)
    n = X.shape[0]
    if n <= K:
        centroids = X[:K].copy()
        if n < K:
            centroids = np.vstack([centroids, rng.uniform(0, 16, (K - n, X.shape[1]))])
        return centroids.astype(np.float32)
    idx = rng.choice(n, K, replace=False)
    centroids = X[idx].copy()
    for _ in range(MAX_ITER):
        diff = X[:, None, :] - centroids[None, :, :]
        dist = np.sum(diff * diff, axis=2)
        labels = np.argmin(dist, axis=1)
        new_centroids = np.zeros_like(centroids)
        for k in range(K):
            mask = labels == k
            if np.any(mask):
                new_centroids[k] = X[mask].mean(axis=0)
            else:
                new_centroids[k] = X[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids.astype(np.float32)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # tuning split: last 20% in file order
    tune_start = int(0.8 * n)
    train_idx = np.arange(tune_start)
    tune_idx = np.arange(tune_start, n)

    best_K, best_acc = 1, -1.0
    for K in K_CANDIDATES:
        # train prototypes on train_idx per class
        protos = []
        for c in range(C):
            Xc = X[train_idx][y[train_idx] == c]
            seed = SEED + c * 1000 + K
            protos.append(kmeans_class(Xc, K, seed))
        protos = np.concatenate(protos, axis=0)  # (C*K, d)
        # evaluate on tune_idx
        if len(tune_idx) > 0:
            Xt = X[tune_idx]
            yt = y[tune_idx]
            diff = Xt[:, None, :] - protos[None, :, :]
            dist = np.sum(diff * diff, axis=2)
            pred = np.argmin(dist, axis=1) // K
            acc = np.mean(pred == yt)
        else:
            acc = 0.0
        if acc > best_acc:
            best_acc, best_K = acc, K

    # final training on all data
    protos = []
    for c in range(C):
        Xc = X[y == c]
        seed = SEED + c * 1000 + best_K
        protos.append(kmeans_class(Xc, best_K, seed))
    protos = np.concatenate(protos, axis=0).astype(np.float32)  # (C*K, d)

    # write weights.bin
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4I", magic, C, best_K, d)
    out += protos.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (uint8). Output is one byte: class index (0..C-1).
 * Weights format: uint32 magic=0x50524F54, uint32 C, uint32 K, uint32 d,
 * then C*K*d float32 prototypes (row-major: class 0 proto 0..K-1, class 1...). */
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
    uint32_t C = hd[1], K = hd[2], d = hd[3];
    if (C == 0 || K == 0 || d == 0 || C > 256 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t proto_count = (size_t)C * K;
    size_t expected = 16 + proto_count * d * sizeof(float);
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }
        float best_dist = 1e30f; uint32_t best_proto = 0;
        for (size_t p = 0; p < proto_count; p++) {
            const float *proto = protos + p * d;
            float dist = 0.0f;
            for (uint32_t j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_proto = p; }
        }
        unsigned char cls = (unsigned char)(best_proto / K);
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```