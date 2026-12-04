```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means centroids).
Why: optdigits 8x8 images have strong spatial structure; prototypes capture class-conditional modes better than a linear model. With K=3 prototypes/class (30 total), inference is ~30*64=1920 FLOPs — far cheaper than label-linear's 64*256 table lookups — while typically reaching ~97-98% on this dataset.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5000.
```

```python
"""label-proto: prototype-based classifier (per-class k-means centroids) for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single-thread, stdlib+numpy only.
Weights format (little-endian):
  uint32 magic=0x50524F54 ('PROT'), uint32 d, uint32 C, uint32 K
  float32 mean[d], float32 std[d]
  float32 proto[K*C][d]  (row-major: all prototypes for class 0, then class 1, ...)"""
import json, struct, sys
import numpy as np

SEED = 1
K = 3  # prototypes per class
KMEANS_ITERS = 50
KMEANS_RESTARTS = 10


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_pp_init(X, k, rng):
    """k-means++ initialization (deterministic given rng)."""
    n = X.shape[0]
    idx = rng.integers(n)
    centers = [X[idx].copy()]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for _ in range(1, k):
        d = ((X - centers[-1]) ** 2).sum(axis=1)
        np.minimum(dist2, d, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centers.append(X[idx].copy())
    return np.stack(centers)


def kmeans(X, k, rng, max_iter=KMEANS_ITERS):
    """Single k-means run with k-means++ init."""
    centers = kmeans_pp_init(X, k, rng)
    for _ in range(max_iter):
        # Assign
        diff = X[:, None, :] - centers[None, :, :]  # (n, k, d)
        dist2 = (diff ** 2).sum(axis=2)
        assign = dist2.argmin(axis=1)
        # Update
        new_centers = np.zeros_like(centers)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(k):
            mask = (assign == i)
            if mask.any():
                new_centers[i] = X[mask].mean(axis=0)
                counts[i] = mask.sum()
            else:
                # Re-initialize empty cluster to random point
                new_centers[i] = X[rng.integers(X.shape[0])]
                counts[i] = 1
        if np.allclose(centers, new_centers):
            centers = new_centers
            break
        centers = new_centers
    return centers


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Per-pixel z-score normalization (same as label-linear)
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xn = ((X - mean) / std).astype(np.float32)

    # Learn K prototypes per class
    prototypes = np.zeros((K * C, d), dtype=np.float32)
    for c in range(C):
        Xc = Xn[y == c]
        if len(Xc) == 0:
            # Fallback: random points from overall data
            idx = rng.choice(len(Xn), K, replace=False)
            prototypes[c * K:(c + 1) * K] = Xn[idx]
            continue
        # Multiple restarts, pick best by inertia
        best_centers = None
        best_inertia = np.inf
        for _ in range(KMEANS_RESTARTS):
            centers = kmeans(Xc, K, rng)
            # Compute inertia
            diff = Xc[:, None, :] - centers[None, :, :]
            dist2 = (diff ** 2).sum(axis=2)
            inertia = dist2.min(axis=1).sum()
            if inertia < best_inertia:
                best_inertia = inertia
                best_centers = centers
        prototypes[c * K:(c + 1) * K] = best_centers

    # Write weights
    out = struct.pack("<4I", 0x50524F54, d, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output: one byte class index (0..C-1).
 * Weights format (little-endian):
 *   uint32 magic=0x50524F54, uint32 d, uint32 C, uint32 K
 *   float32 mean[d], float32 std[d]
 *   float32 proto[K*C][d]  (row-major: class 0 protos, then class 1, ...) */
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    uint32_t d = hd[1], C = hd[2], K = hd[3];
    if (C < 1 || C > 256 || K < 1 || d < 1) { fprintf(stderr, "bad header dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 2 * 4 + (size_t)K * C * d * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *proto = std + d;  // [K*C][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = (float *)malloc(d * sizeof(float));
    float *dist = (float *)malloc(K * C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != d) { fprintf(stderr, "item %ld is %u bytes, not %u\n", i, k, d); return 3; }

        // Normalize
        for (uint32_t j = 0; j < d; j++) {
            xn[j] = (xi[j] - mean[j]) / std[j];
        }

        // Compute squared distances to all prototypes
        for (uint32_t p = 0; p < K * C; p++) {
            float sum = 0.0f;
            const float *w = proto + (size_t)p * d;
            for (uint32_t j = 0; j < d; j++) {
                float diff = xn[j] - w[j];
                sum += diff * diff;
            }
            dist[p] = sum;
        }

        // Find nearest prototype, return its class
        uint32_t best_p = 0;
        for (uint32_t p = 1; p < K * C; p++) {
            if (dist[p] < dist[best_p]) best_p = p;
        }
        unsigned char best_c = best_p / K;
        put_rec(stdout, &best_c, 1);
    }
    return 0;
}
```