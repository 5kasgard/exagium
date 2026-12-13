```hypothesis
Prototype-based classifier (label-proto): learn K=4 prototypes per class via k-means++ (fixed seed) on the training
set, then classify by nearest prototype (squared Euclidean distance). Exploits the 8x8 spatial structure better than a
linear model; inference is O(C*K*d) = 10*4*64 = 2560 FLOPs/item, far cheaper than k-NN and competitive with linear.
Fails if prototypes don't capture class variation (dev accuracy ≤ label-linear).
```
```python
"""label-proto: prototype classifier (k-means++ per class, fixed seed). python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 4
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_plusplus(X, k, rng):
    """X: (n, d) float32, return (k, d) centroids"""
    n, d = X.shape
    centroids = np.empty((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        # squared distances to nearest centroid
        diff = X[:, None, :] - centroids[:i][None, :, :]  # (n, i, d)
        dist2 = np.sum(diff * diff, axis=2)  # (n, i)
        min_dist2 = np.min(dist2, axis=1)  # (n,)
        # sample proportional to min_dist2
        probs = min_dist2 / (np.sum(min_dist2) + 1e-12)
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    return centroids

def kmeans(X, init_centroids, max_iter=100):
    """Lloyd's algorithm, return final centroids"""
    centroids = init_centroids.copy()
    n, d = X.shape
    k = centroids.shape[0]
    for _ in range(max_iter):
        # assign
        diff = X[:, None, :] - centroids[None, :, :]  # (n, k, d)
        dist2 = np.sum(diff * diff, axis=2)  # (n, k)
        labels = np.argmin(dist2, axis=1)  # (n,)
        # update
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = labels[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for j in range(k):
            if counts[j] > 0:
                new_centroids[j] /= counts[j]
            else:
                # reassign empty cluster to random point
                new_centroids[j] = X[np.random.randint(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    # normalize to [0,1] for better k-means (pixels 0..16)
    X = X_bytes.astype(np.float32) / 16.0

    all_prototypes = []
    proto_labels = []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            # shouldn't happen, but fallback: random
            centroids = rng.uniform(0, 1, (K_PER_CLASS, d)).astype(np.float32)
        elif len(Xc) <= K_PER_CLASS:
            # duplicate if too few
            idx = rng.choice(len(Xc), K_PER_CLASS, replace=True)
            centroids = Xc[idx]
        else:
            init = kmeans_plusplus(Xc, K_PER_CLASS, rng)
            centroids = kmeans(Xc, init, MAX_ITER)
        all_prototypes.append(centroids)
        proto_labels.extend([c] * K_PER_CLASS)

    prototypes = np.vstack(all_prototypes).astype(np.float32)  # (C*K, d)
    proto_labels = np.array(proto_labels, dtype=np.uint8)      # (C*K,)

    # weights format: magic, d, C, K, prototypes[C*K][d] as float32, labels[C*K] as uint8
    magic = 0x50524F54  # "PROT"
    n_proto = C * K_PER_CLASS
    out = struct.pack("<4i", magic, d, C, K_PER_CLASS)
    out += prototypes.tobytes()
    out += proto_labels.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* label-proto: nearest prototype classifier. ./infer weights.bin in.rec N */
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
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)(wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24);
    int C = (int)(wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24);
    int K = (int)(wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24);
    int n_proto = C * K;
    long expected = 16L + (long)n_proto * d * 4 + (long)n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *prototypes = (const float *)(wb + 16);
    const unsigned char *proto_labels = wb + 16 + (long)n_proto * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xnorm[j] = xi[j] / 16.0f;
        float best_dist2 = 1e30f;
        unsigned char best_label = 0;
        for (int p = 0; p < n_proto; p++) {
            const float *proto = prototypes + (long)p * d;
            float dist2 = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - proto[j];
                dist2 += diff * diff;
            }
            if (dist2 < best_dist2) {
                best_dist2 = dist2;
                best_label = proto_labels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```