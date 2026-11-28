```hypothesis
Family: label-proto (prototype classifier with 3 prototypes per class via per-class k-means).
Why: Digits exhibit multiple writing styles per class; prototypes capture modes better than a single linear decision boundary. Inference uses 30×64 dot products (~1920 FMAs), comparable to label-linear's table lookups.
Failure: Dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5058.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 3
MAX_ITER = 20

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp(X, k, rng):
    n, d = X.shape
    centroids = np.empty((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx].astype(np.float32)
    dist2 = np.sum((X - centroids[0])**2, axis=1)
    for j in range(1, k):
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[j] = X[idx].astype(np.float32)
        new_dist2 = np.sum((X - centroids[j])**2, axis=1)
        dist2 = np.minimum(dist2, new_dist2)
    return centroids

def kmeans(X, k, rng, max_iter=20):
    centroids = kmeans_pp(X, k, rng)
    for _ in range(max_iter):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff**2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        for i in range(k):
            mask = (labels == i)
            if np.any(mask):
                new_centroids[i] = X[mask].mean(axis=0)
            else:
                idx = rng.integers(X.shape[0])
                new_centroids[i] = X[idx]
        if np.allclose(centroids, new_centroids):
            centroids = new_centroids
            break
        centroids = new_centroids
    return centroids.astype(np.float32)

def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    types = card["input"]["types"]
    C = card["classes"]
    for t in types:
        if t != "ordinal":
            raise ValueError("label-proto requires all ordinal features")
    
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    
    all_centroids = []
    all_labels = []
    
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            raise ValueError(f"No samples for class {c}")
        class_rng = np.random.default_rng(SEED + c + 1)
        cents = kmeans(Xc, K_PER_CLASS, class_rng, MAX_ITER)
        all_centroids.append(cents)
        all_labels.extend([c] * K_PER_CLASS)
    
    centroids = np.vstack(all_centroids)
    proto_labels = np.array(all_labels, dtype=np.uint8)
    n_proto = centroids.shape[0]
    cent_norms = np.sum(centroids**2, axis=1, dtype=np.float32)
    
    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, n_proto, C)
    out += centroids.astype("<f4").tobytes()
    out += proto_labels.tobytes()
    out += cent_norms.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_proto = hd[2], C = hd[3];
    if (d <= 0 || n_proto <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 4L * n_proto * d + n_proto + 4L * n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *centroids = (const float *)(hd + 4);
    const unsigned char *proto_labels = (const unsigned char *)(centroids + (long)n_proto * d);
    const float *cent_norms = (const float *)(proto_labels + n_proto);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_score = -1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < n_proto; p++) {
            const float *c = centroids + (long)p * d;
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += xi[j] * c[j];
            float score = dot - 0.5f * cent_norms[p];
            if (score > best_score) { best_score = score; best_class = proto_labels[p]; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```