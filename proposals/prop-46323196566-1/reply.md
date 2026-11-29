```hypothesis
Family: label-proto (prototype classifier with k=2 prototypes/class).
Why: Optdigits 8x8 images have non-linear class boundaries; prototypes capture intra-class modes (e.g., open/closed '4') better than a linear model. With 20 prototypes × 64 dims = 1280 FLOPs/item and tiny weights (5.6 KiB, L1-resident), inference should be faster than label-linear's 640 table lookups + cache misses.
Fail signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 5059.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
K_PROTOS = 2

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng, max_iter=100):
    n, d = X.shape
    centers = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centers[0] = X[idx].astype(np.float32)
    for i in range(1, k):
        dists = np.full(n, np.inf, dtype=np.float32)
        for j in range(i):
            d2 = np.sum((X - centers[j])**2, axis=1)
            np.minimum(dists, d2, out=dists)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centers[i] = X[idx].astype(np.float32)
    for _ in range(max_iter):
        dists = np.zeros((n, k), dtype=np.float32)
        for j in range(k):
            dists[:, j] = np.sum((X - centers[j])**2, axis=1)
        labels = np.argmin(dists, axis=1)
        new_centers = np.zeros_like(centers)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(n):
            c = labels[j]
            new_centers[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_centers[c] /= counts[c]
            else:
                idx = rng.integers(n)
                new_centers[c] = X[idx]
        if np.allclose(centers, new_centers):
            break
        centers = new_centers
    return centers

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    
    X = X_bytes.astype(np.float32)
    means = X.mean(axis=0).astype(np.float32)
    stds = X.std(axis=0).astype(np.float32)
    stds[stds == 0] = 1.0
    X_norm = (X - means) / stds
    
    rng = np.random.default_rng(SEED)
    protos = np.zeros((C * K_PROTOS, d), dtype=np.float32)
    
    for c in range(C):
        Xc = X_norm[y == c]
        if len(Xc) == 0:
            protos[c*K_PROTOS:(c+1)*K_PROTOS] = rng.normal(0, 1, (K_PROTOS, d)).astype(np.float32)
        else:
            centers = kmeans(Xc, K_PROTOS, rng)
            protos[c*K_PROTOS:(c+1)*K_PROTOS] = centers
    
    magic = 0x544F5250  # 'PROT'
    out = struct.pack("<4i", magic, d, K_PROTOS, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (C < 1 || C > 256 || K < 1 || K > 10 || d != 64) {
        fprintf(stderr, "bad weights params\n"); return 3;
    }
    long expected = 16 + 4L * d * 2 + 4L * C * K * d;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    
    const float *means = (const float *)(hd + 4);
    const float *stds = means + d;
    const float *protos = stds + d;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xnorm = malloc(sizeof(float) * d);
    float *class_dists = malloc(sizeof(float) * C);
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        
        for (int j = 0; j < d; j++) {
            xnorm[j] = (xi[j] - means[j]) / stds[j];
        }
        
        for (int c = 0; c < C; c++) class_dists[c] = INFINITY;
        
        for (int p = 0; p < C * K; p++) {
            const float *proto = protos + (long)p * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xnorm[j] - proto[j];
                dist += diff * diff;
            }
            int c = p / K;
            if (dist < class_dists[c]) class_dists[c] = dist;
        }
        
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (class_dists[c] < class_dists[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```