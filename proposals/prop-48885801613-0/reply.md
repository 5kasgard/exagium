```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means).
Why: Optdigits classes form tight clusters in the 64-d z-scored pixel space; a small set of prototypes per class (K=3–5) captures the structure of 1-NN (dev 0.9718) with constant-time inference. The model adds only per-pixel mean/std and K×10 centroids (≈10 KB), and inference is a single pass over centroids (∼K×10×64 multiply-adds), faster than label-mlp16. Failure mode: if digits are not well-clustered (e.g., heavy overlap), accuracy drops to label-linear levels.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
MAX_K = 8
MAX_ITER = 100
TOL = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(X_class, K, rng, max_iter=MAX_ITER, tol=TOL):
    n_c, d = X_class.shape
    if n_c == 0:
        return rng.uniform(-1, 1, (K, d)).astype(np.float32)
    if n_c <= K:
        centroids = X_class[:K].copy()
        if n_c < K:
            extra = rng.uniform(-1, 1, (K - n_c, d)).astype(np.float32)
            centroids = np.vstack([centroids, extra])
        return centroids
    centroids = np.zeros((K, d), np.float32)
    idx = rng.integers(n_c)
    centroids[0] = X_class[idx]
    for k in range(1, K):
        dists = np.full(n_c, np.inf, np.float32)
        for j in range(k):
            diff = X_class - centroids[j]
            d2 = np.sum(diff * diff, axis=1)
            np.minimum(dists, d2, out=dists)
        probs = dists / dists.sum()
        idx = rng.choice(n_c, p=probs)
        centroids[k] = X_class[idx]
    for _ in range(max_iter):
        dists = np.zeros((n_c, K), np.float32)
        for k in range(K):
            diff = X_class - centroids[k]
            dists[:, k] = np.sum(diff * diff, axis=1)
        assign = np.argmin(dists, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(K, np.int32)
        for i in range(n_c):
            k = assign[i]
            new_centroids[k] += X_class[i]
            counts[k] += 1
        for k in range(K):
            if counts[k] == 0:
                idx = rng.integers(n_c)
                new_centroids[k] = X_class[idx]
            else:
                new_centroids[k] /= counts[k]
        shift = np.sum((new_centroids - centroids) ** 2)
        centroids = new_centroids
        if shift < tol:
            break
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)
    
    val_start = int(0.8 * n)
    if val_start == n:
        val_start = n - 1
    
    X_train_full = X[:val_start].astype(np.float64)
    y_train = y[:val_start]
    X_val = X[val_start:].astype(np.float64)
    y_val = y[val_start:]
    
    mean = X_train_full.mean(axis=0)
    std = X_train_full.std(axis=0)
    std[std == 0] = 1.0
    
    Z_train = ((X_train_full - mean) / std).astype(np.float32)
    Z_val = ((X_val - mean) / std).astype(np.float32)
    
    best_K = 1
    best_acc = -1.0
    
    for K in range(1, MAX_K + 1):
        all_centroids = []
        for c in range(C):
            Xc = Z_train[y_train == c]
            cents = kmeans_class(Xc, K, rng)
            all_centroids.append(cents)
        all_centroids = np.vstack(all_centroids)
        
        n_val = Z_val.shape[0]
        z_norm = np.sum(Z_val ** 2, axis=1, keepdims=True)
        c_norm = np.sum(all_centroids ** 2, axis=1, keepdims=True).T
        dot = Z_val @ all_centroids.T
        dists = z_norm - 2 * dot + c_norm
        preds = np.argmin(dists, axis=1) // K
        acc = np.mean(preds == y_val)
        if acc > best_acc:
            best_acc = acc
            best_K = K
    
    mean_all = X.mean(axis=0).astype(np.float32)
    std_all = X.std(axis=0).astype(np.float32)
    std_all[std_all == 0] = 1.0
    Z_all = ((X.astype(np.float32) - mean_all) / std_all).astype(np.float32)
    
    all_centroids = []
    for c in range(C):
        Xc = Z_all[y == c]
        cents = kmeans_class(Xc, best_K, rng)
        all_centroids.append(cents)
    all_centroids = np.vstack(all_centroids).astype(np.float32)
    
    magic = 0x544F5250
    out = struct.pack("<IIII", magic, d, best_K, C)
    out += mean_all.astype("<f4").tobytes()
    out += std_all.astype("<f4").tobytes()
    out += all_centroids.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], K = (int)hd[2], C = (int)hd[3];
    if (d != 64 || C != 10 || K < 1 || K > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)K * C * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }
    
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *centroids = std + d;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }
        
        float best_dist = 1e30f;
        int best_class = 0;
        for (int c = 0; c < K * C; c++) {
            const float *cent = centroids + (long)c * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cent[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = c / K;
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```