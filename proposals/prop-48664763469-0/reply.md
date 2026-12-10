```hypothesis
Prototype-based classifier (LVQ) with 4 prototypes per class. Optdigits classes have multimodal distributions (different writing styles per digit); prototypes capture this non-linearity better than a single linear separator. Inference computes 40×64 squared distances (~2560 ops), faster than label-mlp16 (8685 Ir/item). Expected dev accuracy >0.9613 (label-linear) at lower cost. Failure: accuracy ≤0.9613 or Ir/item ≥8685.
```
```python
"""Prototype family (LVQ / nearest prototypes) for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns P prototypes per class via k-means on training data.
Exports: int32 magic 0x50524F54, d, P, C; float32 prototypes[C*P*d] (class-major, then prototype, then feature)."""
import json, struct, sys

import numpy as np

SEED = 1
P = 4  # prototypes per class
KMEANS_ITERS = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    """X: (n, d) float32, returns (k, d) centroids."""
    n, d = X.shape
    # Deterministic initialization: pick k random samples
    idx = rng.choice(n, size=k, replace=False)
    centroids = X[idx].copy()
    for _ in range(KMEANS_ITERS):
        # Assign
        diff = X[:, None, :] - centroids[None, :, :]  # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)          # (n, k)
        assign = np.argmin(dist2, axis=1)            # (n,)
        # Update
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for j in range(k):
            if counts[j] > 0:
                new_centroids[j] /= counts[j]
            else:
                # Re-initialize empty cluster to a random point
                new_centroids[j] = X[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    prototypes = np.zeros((C, P, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            prototypes[c] = 0
        elif len(Xc) <= P:
            # Fewer samples than prototypes: pad with the samples we have
            prototypes[c, :len(Xc)] = Xc
            if len(Xc) < P:
                prototypes[c, len(Xc):] = Xc[0]
        else:
            prototypes[c] = kmeans(Xc, P, rng)

    # Flatten to (C*P*d) in class-major, prototype, feature order
    flat = prototypes.reshape(-1).astype("<f4")
    out = struct.pack("<4i", 0x50524F54, d, P, C) + flat.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Prototype family (nearest prototypes) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class of the nearest prototype (squared Euclidean).
 * Weights format: int32 magic 0x50524F54, d, P, C; float32 prototypes[C*P*d] (class-major). */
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
    if (C < 1 || C > 256 || P < 1 || d != 64 || nw != 16 + 4L * (long)C * P * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *prototypes = (const float *)(hd + 4);  // [C*P*d]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *buf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) buf[j] = (float)xi[j];
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                const float *proto = prototypes + ((long)c * P + p) * d;
                float dist2 = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = buf[j] - proto[j];
                    dist2 += diff * diff;
                }
                if (dist2 < best_dist) {
                    best_dist = dist2;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```