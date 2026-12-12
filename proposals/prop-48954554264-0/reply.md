```hypothesis
Family: label-proto (prototype-based classifier). Each class represented by K=4 prototypes learned via k-means on training data (fixed seed per class for determinism). Inference finds the class whose nearest prototype minimizes squared Euclidean distance. Optdigits has multi-modal classes (writing styles); prototypes capture this better than a single linear decision boundary. Expected dev accuracy >0.965. If accuracy ≤0.9613 (label-linear), the hypothesis fails.
```

```python
import json, struct, sys
import numpy as np

SEED = 42
K = 4  # prototypes per class
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(X_class, K, rng):
    """X_class: (n, d) float32. Return (K, d) centroids."""
    n, d = X_class.shape
    if n <= K:
        centroids = np.zeros((K, d), dtype=np.float32)
        centroids[:n] = X_class
        if n > 0:
            mean = X_class.mean(axis=0)
            centroids[n:] = mean
        return centroids
    idx = rng.choice(n, size=K, replace=False)
    centroids = X_class[idx].copy()
    for _ in range(MAX_ITER):
        diff = X_class[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, dtype=np.int32)
        for i in range(n):
            k = assign[i]
            new_centroids[k] += X_class[i]
            counts[k] += 1
        for k in range(K):
            if counts[k] > 0:
                new_centroids[k] /= counts[k]
            else:
                new_centroids[k] = X_class[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    X = X_bytes.astype(np.float32)
    all_protos = []
    proto_classes = []
    for c in range(C):
        mask = (y == c)
        Xc = X[mask]
        rng = np.random.default_rng(SEED + c)
        protos = kmeans_class(Xc, K, rng)
        all_protos.append(protos)
        proto_classes.extend([c] * K)
    all_protos = np.vstack(all_protos)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    magic = 0x544F5250  # 'PROT' little-endian
    out = struct.pack("<4i", magic, d, K, C)
    out += all_protos.astype("<f4").tobytes()
    out += proto_classes.tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || K != 4 || C != 10) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int nprotos = C * K;
    long expected = 16 + (long)nprotos * d * 4 + nprotos;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }
    const float *protos = (const float *)(hd + 4);
    const unsigned char *proto_class = (const unsigned char *)protos + (long)nprotos * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * nprotos);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < nprotos; p++) {
            float sum = 0.0f;
            const float *proto = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                sum += diff * diff;
            }
            dist[p] = sum;
        }
        float best_class_dist[10];
        for (int c = 0; c < C; c++) best_class_dist[c] = 1e30f;
        for (int p = 0; p < nprotos; p++) {
            int c = proto_class[p];
            if (dist[p] < best_class_dist[c]) best_class_dist[c] = dist[p];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (best_class_dist[c] < best_class_dist[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```