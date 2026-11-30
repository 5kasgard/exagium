```hypothesis
Family: label-lvq (Learning Vector Quantization). Uses 3 prototypes per class (30 total) initialized by per-class k-means and refined with LVQ1. Expects to beat label-linear (0.9613) on optdigits because prototypes capture non-linear class boundaries, while inference remains cheap (30*64 dot products). If dev accuracy <= 0.9613, the family does not improve over linear.
```

```python
"""label-lvq: Learning Vector Quantization for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. 3 prototypes per class, k-means init + LVQ1 refinement.
Weights format: magic 0x4C565131, int32 P, d, C; float32 P*d prototypes; uint8 P labels."""
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
LVQ_EPOCHS = 10
LVQ_LR_START = 0.1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng, max_iter=100):
    n = X.shape[0]
    if n <= k:
        return X.astype(np.float32)
    # Randomly choose k distinct samples as initial centroids
    idx = rng.choice(n, size=k, replace=False)
    centroids = X[idx].astype(np.float32)
    for _ in range(max_iter):
        # Assign each point to nearest centroid
        diff = X[:, None, :] - centroids[None, :, :]  # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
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
                # Re-initialize empty cluster with a random point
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
    d = X.shape[1]
    rng = np.random.default_rng(SEED)

    # Per-class k-means
    prototypes = []
    proto_labels = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            continue
        centroids = kmeans(Xc, PROTOS_PER_CLASS, rng)
        prototypes.append(centroids)
        proto_labels.extend([c] * len(centroids))
    prototypes = np.vstack(prototypes)  # (P, d)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    P = prototypes.shape[0]

    # LVQ1 refinement
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    for epoch in range(LVQ_EPOCHS):
        lr = LVQ_LR_START * (1.0 - epoch / LVQ_EPOCHS)
        order = rng.permutation(n)
        for idx in order:
            x = Xf[idx]
            # Compute squared distances to all prototypes
            diff = prototypes - x  # (P, d)
            dist2 = np.sum(diff * diff, axis=1)
            nearest = np.argmin(dist2)
            if proto_labels[nearest] == y[idx]:
                prototypes[nearest] += lr * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= lr * (x - prototypes[nearest])

    # Write weights.bin
    magic = 0x4C565131  # "LVQ1"
    header = struct.pack("<4i", magic, P, d, C)
    proto_bytes = prototypes.astype("<f4").tobytes()
    label_bytes = proto_labels.astype("<u1").tobytes()
    with open(sys.argv[4], "wb") as f:
        f.write(header + proto_bytes + label_bytes)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class of nearest prototype.
 * Weights format: magic 0x4C565131, int32 P, d, C; float32 P*d prototypes (row-major); uint8 P labels. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int P = hd[1], d = hd[2], C = hd[3];
    if (P <= 0 || d != 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * P * d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *prototypes = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)(prototypes + (long)P * d);

    // Precompute squared norms of prototypes
    float *proto_norm2 = malloc(sizeof(float) * P);
    for (int i = 0; i < P; i++) {
        float sum = 0.0f;
        const float *p = prototypes + (long)i * d;
        for (int j = 0; j < d; j++) sum += p[j] * p[j];
        proto_norm2[i] = sum;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dots = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // Compute dot products with all prototypes
        for (int p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (int j = 0; j < d; j++) sum += xi[j] * proto[j];
            dots[p] = sum;
        }

        // Find nearest prototype (minimum squared distance = -2*dot + norm2, ignoring constant |x|^2)
        int best = 0;
        float best_val = -2.0f * dots[0] + proto_norm2[0];
        for (int p = 1; p < P; p++) {
            float val = -2.0f * dots[p] + proto_norm2[p];
            if (val < best_val) { best_val = val; best = p; }
        }

        unsigned char out = proto_labels[best];
        put_rec(stdout, &out, 1);
    }

    free(proto_norm2);
    free(dots);
    if (x) free(x);
    return 0;
}
```