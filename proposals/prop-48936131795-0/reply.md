```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means).
Why: Handwritten digits exhibit multiple distinct writing styles per class; a small set of prototypes (k=4) captures intra-class variation better than a single linear boundary. Training is deterministic (fixed-seed k-means on z-scored pixels), inference computes only ~30×64=1920 squared differences — faster than label-linear's table lookups.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5058.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
K = 4
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng, max_iter=100):
    n, d = X.shape
    if n <= k:
        centroids = X.copy()
        if n < k:
            extra = rng.choice(X, k - n, replace=True)
            centroids = np.vstack([centroids, extra])
        return centroids
    idx = rng.choice(n, k, replace=False)
    centroids = X[idx].copy()
    for _ in range(max_iter):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_centroids[c] /= counts[c]
            else:
                new_centroids[c] = X[rng.integers(n)]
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

    X = X_bytes.astype(np.float64)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    X_z = (X - mean) / std

    prototypes = []
    for c in range(C):
        Xc = X_z[y == c]
        if len(Xc) == 0:
            proto = np.zeros((K, d), np.float32)
        else:
            proto = kmeans(Xc.astype(np.float32), K, rng, MAX_ITER).astype(np.float32)
        prototypes.append(proto)
    prototypes = np.vstack(prototypes)

    inv_std = (1.0 / std).astype(np.float32)
    mean = mean.astype(np.float32)
    out = struct.pack("<4i", 0x50524F31, d, K, C)
    out += mean.tobytes()
    out += inv_std.tobytes()
    out += prototypes.tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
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
    if (nw < 16 || hd[0] != 0x50524F31) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d <= 0 || K <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * d * 2 + 4L * (long)C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *inv_std = mean + d;
    const float *prototypes = inv_std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *dist = malloc(sizeof(float) * C * K);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        for (int p = 0; p < C * K; p++) {
            const float *proto = prototypes + (long)p * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - proto[j];
                sum += diff * diff;
            }
            dist[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < C * K; p++) {
            if (dist[p] < dist[best_p]) best_p = p;
        }
        unsigned char best_class = best_p / K;
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```