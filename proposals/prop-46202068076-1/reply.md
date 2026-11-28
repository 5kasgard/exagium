```hypothesis
Family: label-proto (per-class k-means prototypes, nearest-neighbor classification).
Why: Optdigits has distinct intra-class modes (writing styles); 3–4 prototypes per class capture non-linear boundaries better than a single linear hyperplane. With K=3–4 (30–40 prototypes), inference cost ~3–4× label-linear (~15k–20k Ir/item) but should exceed 0.97 accuracy.
Failure: If dev accuracy ≤ 0.965 or Ir/item > 25000, the trade-off is not worthwhile vs label-mlp16.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
K_CHOICES = [1, 2, 3, 4, 5]
KMEANS_ITERS = 20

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
    centroids[0] = X[idx]
    dist2 = np.sum((X - centroids[0])**2, axis=1)
    for i in range(1, k):
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
        new_dist2 = np.sum((X - centroids[i])**2, axis=1)
        np.minimum(dist2, new_dist2, out=dist2)
    return centroids

def kmeans(X, k, rng, max_iter=20):
    n, d = X.shape
    centroids = kmeans_pp(X, k, rng)
    for _ in range(max_iter):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff**2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, dtype=np.int32)
        for i in range(n):
            c = assign[i]
            new_centroids[c] += X[i]
            counts[c] += 1
        for c in range(k):
            if counts[c] == 0:
                idx = rng.integers(n)
                new_centroids[c] = X[idx]
            else:
                new_centroids[c] /= counts[c]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def train_prototypes(X, y, K, C, seed):
    d = X.shape[1]
    all_centroids = np.empty((C * K, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            centroids = np.zeros((K, d), dtype=np.float32)
        elif len(Xc) <= K:
            centroids = np.zeros((K, d), dtype=np.float32)
            centroids[:len(Xc)] = Xc
        else:
            rng = np.random.default_rng(seed + c * 1000)
            centroids = kmeans(Xc, K, rng, KMEANS_ITERS)
        all_centroids[c * K:(c + 1) * K] = centroids
    return all_centroids

def predict_proto(X, centroids, K, C):
    Xf = X.astype(np.float32)
    n = Xf.shape[0]
    xx = np.sum(Xf**2, axis=1)
    cc = np.sum(centroids**2, axis=1)
    best_dist = np.full(n, np.inf, dtype=np.float32)
    best_class = np.zeros(n, dtype=np.int64)
    for j in range(C * K):
        dot = Xf @ centroids[j]
        dist = xx - 2 * dot + cc[j]
        mask = dist < best_dist
        best_dist[mask] = dist[mask]
        best_class[mask] = j // K
    return best_class

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]
    n_train = int(0.8 * n)
    X_tr, y_tr = X[:n_train], y[:n_train]
    X_tune, y_tune = X[n_train:], y[n_train:]
    
    best_K = 1
    best_acc = -1.0
    for K in K_CHOICES:
        centroids = train_prototypes(X_tr, y_tr, K, C, SEED)
        pred = predict_proto(X_tune, centroids, K, C)
        acc = np.mean(pred == y_tune)
        if acc > best_acc:
            best_acc = acc
            best_K = K
    centroids = train_prototypes(X, y, best_K, C, SEED)
    magic = 0x50524F54
    out = struct.pack("<4i", magic, d, best_K, C)
    out += centroids.astype("<f4").tobytes()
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
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1) { fprintf(stderr, "bad weights params\n"); return 3; }
    long expected = 16 + 4L * C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *centroids = (const float *)(hd + 4);
    float *centroid_norm = malloc(C * K * sizeof(float));
    for (int j = 0; j < C * K; j++) {
        float sum = 0.0f;
        const float *c = centroids + (long)j * d;
        for (int i = 0; i < d; i++) sum += c[i] * c[i];
        centroid_norm[j] = sum;
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float xx = 0.0f;
        for (int j = 0; j < d; j++) {
            float v = (float)xi[j];
            xx += v * v;
        }
        float best_dist = 1e30f;
        int best_class = 0;
        for (int j = 0; j < C * K; j++) {
            const float *c = centroids + (long)j * d;
            float dot = 0.0f;
            for (int ii = 0; ii < d; ii++) dot += (float)xi[ii] * c[ii];
            float dist = xx - 2.0f * dot + centroid_norm[j];
            if (dist < best_dist) {
                best_dist = dist;
                best_class = j / K;
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    free(centroid_norm);
    return 0;
}
```