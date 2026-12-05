```hypothesis
Family: label-proto (prototype-based nearest-centroid classifier).  
Why: Optdigits pixels are ordinal 0..16; classes form tight clusters in the normalized 64-D space. A small set of per-class centroids (K=1..5) captures non-linear boundaries with a linear cost in K (distance to C*K centroids).  
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 2× label-linear (~10k), the family does not justify its complexity.
```
```python
"""label-proto: prototype-based nearest-centroid classifier.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only.
Weights format (little-endian):
  uint32 magic = 0x50524F54 ('PROT')
  int32  d, C, K
  float32 feature_mean[d], feature_std[d]
  float32 centroids[C*K*d]  (class-major: all centroids of class 0, then class 1, ...)
"""
import json, math, struct, sys

import numpy as np

SEED = 1
K_CANDIDATES = [1, 2, 3, 4, 5]  # tuned on last 20% of train
KMEANS_ITER = 100
KMEANS_N_INIT = 10
TUNE_FRAC = 0.2


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_class(Xc, K, rng):
    """Return (centroids[K, d], inertia) for one class."""
    n, d = Xc.shape
    if n <= K:
        # Pad with zeros if fewer samples than K
        cents = np.zeros((K, d), np.float32)
        cents[:n] = Xc
        return cents, 0.0
    best_cents, best_inertia = None, float('inf')
    for _ in range(KMEANS_N_INIT):
        # k-means++ init (deterministic via rng)
        idx = rng.choice(n, size=K, replace=False)
        cents = Xc[idx].copy()
        for _ in range(KMEANS_ITER):
            # Assign
            dists = ((Xc[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
            labels = dists.argmin(axis=1)
            # Update
            new_cents = np.zeros_like(cents)
            counts = np.zeros(K, np.int32)
            for i in range(n):
                c = labels[i]
                new_cents[c] += Xc[i]
                counts[c] += 1
            for c in range(K):
                if counts[c]:
                    new_cents[c] /= counts[c]
                else:
                    # Re-initialize empty cluster
                    new_cents[c] = Xc[rng.choice(n)]
            if np.allclose(cents, new_cents):
                cents = new_cents
                break
            cents = new_cents
        # Inertia
        dists = ((Xc[:, None, :] - cents[None, :, :]) ** 2).sum(axis=2)
        inertia = dists.min(axis=1).sum()
        if inertia < best_inertia:
            best_inertia, best_cents = inertia, cents.copy()
    return best_cents, best_inertia


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # Z-score normalization (per feature)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Split train / tune (last 20% in file order)
    split = int(n * (1 - TUNE_FRAC))
    Z_tr, y_tr = Z[:split], y[:split]
    Z_tu, y_tu = Z[split:], y[split:]

    rng = np.random.default_rng(SEED)
    best_K, best_acc = 1, -1.0
    for K in K_CANDIDATES:
        # Train centroids on train split
        cents_all = np.zeros((C, K, d), np.float32)
        for c in range(C):
            Xc = Z_tr[y_tr == c]
            cents_all[c], _ = kmeans_class(Xc, K, rng)
        # Evaluate on tune split
        # Compute squared distances to all centroids
        # Shape: (n_tune, C, K)
        dists = ((Z_tu[:, None, None, :] - cents_all[None, :, :, :]) ** 2).sum(axis=3)
        min_dists = dists.min(axis=2)  # (n_tune, C)
        pred = min_dists.argmin(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_K = acc, K

    # Retrain on all data with best_K
    cents_all = np.zeros((C, best_K, d), np.float32)
    for c in range(C):
        Xc = Z[y == c]
        cents_all[c], _ = kmeans_class(Xc, best_K, rng)

    # Write weights
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, C, best_K)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += cents_all.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-proto inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixel counts). Output: one byte class index.
 * Weights: magic, d, C, K, mean[d], std[d], centroids[C*K*d] (float32 LE).
 * For each item: normalize, find nearest centroid (squared Euclidean), output its class.
 */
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
    if (hd[0] != 0x50524F54) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2], K = (int)hd[3];
    if (d <= 0 || C <= 0 || K <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16L + (long)d * 2 * 4 + (long)C * K * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std  = mean + d;
    const float *cents = std + d;  // [C][K][d]

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        // Normalize
        for (int j = 0; j < d; j++) znorm[j] = (xi[j] - mean[j]) / std[j];
        // Find nearest centroid
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *cent = cents + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = znorm[j] - cent[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```