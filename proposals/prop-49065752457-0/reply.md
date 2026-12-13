```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means).
Why: Optdigits 8x8 images have distinct visual modes per digit; prototypes capture non-linear structure better than linear while staying extremely fast (50 prototypes × 64 dims). Distance-weighted 3-NN on prototypes adds robustness.
Failure signal: dev accuracy ≤ 0.955 (below label-linear's 0.9613) or inference cost ≥ 5000 Ir/item.
```
```python
"""label-proto: prototype classifier (per-class k-means, distance-weighted 3-NN on prototypes).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: fixed seed 1, single thread.
Weights: magic 0x50524F54, d, n_proto, C; float32 mean[d], std[d]; float32 proto[n_proto][d]; uint8 proto_class[n_proto]."""
import json, struct, sys
import numpy as np

SEED = 1
N_PROTO_PER_CLASS = 5  # 5 prototypes per class = 50 total
K_NEIGHBORS = 3        # 3-NN voting on prototypes
MAX_KMEANS_ITER = 100
KMEANS_TOL = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    """Deterministic k-means++ initialization + Lloyd's algorithm."""
    n, d = X.shape
    # k-means++ init
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None, :] - centroids[:i][None, :, :]) ** 2, axis=2), axis=1)
        probs = dist2 / (dist2.sum() + 1e-12)
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    # Lloyd's
    for _ in range(MAX_KMEANS_ITER):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff ** 2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for c in range(k):
            mask = (labels == c)
            if np.any(mask):
                new_centroids[c] = X[mask].mean(axis=0)
                counts[c] = mask.sum()
            else:
                # reassign empty cluster to farthest point from largest cluster
                largest = np.argmax(counts)
                farthest = np.argmax(dist2[:, largest])
                new_centroids[c] = X[farthest]
                counts[c] = 1
        shift = np.sqrt(np.sum((new_centroids - centroids) ** 2, axis=1)).max()
        centroids = new_centroids
        if shift < KMEANS_TOL:
            break
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Z-score each ordinal feature (all are ordinal per card)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Per-class k-means
    prototypes = []
    proto_classes = []
    for c in range(C):
        Xc = Z[y == c]
        if len(Xc) == 0:
            # fallback: use global mean
            proto = np.tile(Z.mean(axis=0), (N_PROTO_PER_CLASS, 1))
        else:
            proto = kmeans(Xc, N_PROTO_PER_CLASS, rng)
        prototypes.append(proto)
        proto_classes.extend([c] * N_PROTO_PER_CLASS)

    prototypes = np.vstack(prototypes).astype(np.float32)  # (n_proto, d)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    n_proto = prototypes.shape[0]

    # Write weights
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, n_proto, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    out += proto_classes.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto infer: ./infer weights.bin in.rec N
 * Prototype classifier: z-score input, squared Euclidean distance to prototypes,
 * inverse-distance weighted 3-NN vote, output class byte. */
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
    if (nw < 16) { fprintf(stderr, "bad weights: too small\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int n_proto = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int C = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    if (d != 64 || C != 10 || n_proto != 50) { fprintf(stderr, "unexpected dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)n_proto * d * 4 + (size_t)n_proto;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size: got %ld expect %zu\n", nw, expected); return 3; }

    const float *mean = (const float *)(wb + 16);
    const float *std = mean + d;
    const float *proto = (const float *)(std + d);
    const unsigned char *proto_class = (const unsigned char *)(proto + (size_t)n_proto * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *dists = malloc(sizeof(float) * n_proto);
    float *votes = malloc(sizeof(float) * C);
    unsigned char best_class;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // z-score
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        // squared Euclidean distances to prototypes
        for (int p = 0; p < n_proto; p++) {
            float sum = 0.0f;
            const float *pr = proto + (size_t)p * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - pr[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }

        // find 3 nearest prototypes (simple selection)
        int idx0 = 0, idx1 = 1, idx2 = 2;
        if (dists[idx1] < dists[idx0]) { int t = idx0; idx0 = idx1; idx1 = t; }
        if (dists[idx2] < dists[idx0]) { int t = idx0; idx0 = idx2; idx2 = t; }
        if (dists[idx2] < dists[idx1]) { int t = idx1; idx1 = idx2; idx2 = t; }
        for (int p = 3; p < n_proto; p++) {
            if (dists[p] < dists[idx0]) {
                idx2 = idx1; idx1 = idx0; idx0 = p;
            } else if (dists[p] < dists[idx1]) {
                idx2 = idx1; idx1 = p;
            } else if (dists[p] < dists[idx2]) {
                idx2 = p;
            }
        }

        // inverse-distance weighted vote
        memset(votes, 0, sizeof(float) * C);
        const float eps = 1e-6f;
        int idxs[3] = {idx0, idx1, idx2};
        for (int k = 0; k < 3; k++) {
            int p = idxs[k];
            float w = 1.0f / (dists[p] + eps);
            votes[proto_class[p]] += w;
        }

        // argmax
        best_class = 0;
        for (int c = 1; c < C; c++) {
            if (votes[c] > votes[best_class]) best_class = (unsigned char)c;
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```