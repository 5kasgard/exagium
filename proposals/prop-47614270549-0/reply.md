```hypothesis
Family: label-proto (nearest-prototype classifier with k-means++ initialization, 3 prototypes per class).
Why: Optdigits classes have multiple writing styles per digit; a single linear separator (label-linear) cannot capture this multimodality. Fixed prototypes give kNN-like accuracy with O(1) inference cost (30×64 distance calculations) and tiny weights (~8 KiB). Deterministic k-means++ with fixed seed ensures reproducibility.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) would show prototypes don't improve over a global linear model.
```
```python
import json, struct, sys
import numpy as np

SEED = 42
N_PROTOS = 3
MAX_ITER = 100
TOL = 1e-4

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_pp(X, k, rng):
    n, d = X.shape
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx].astype(np.float32)
    dist2 = np.sum((X - centroids[0])**2, axis=1)
    for i in range(1, k):
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx].astype(np.float32)
        new_dist2 = np.sum((X - centroids[i])**2, axis=1)
        dist2 = np.minimum(dist2, new_dist2)
    return centroids

def kmeans(X, k, rng, max_iter=100, tol=1e-4):
    centroids = kmeans_pp(X, k, rng)
    for _ in range(max_iter):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff**2, axis=2)
        labels = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        for i in range(k):
            mask = (labels == i)
            if mask.any():
                new_centroids[i] = X[mask].mean(axis=0)
            else:
                new_centroids[i] = X[rng.integers(X.shape[0])]
        shift = np.sqrt(np.sum((new_centroids - centroids)**2, axis=1)).max()
        centroids = new_centroids
        if shift < tol:
            break
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    all_protos = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            protos = rng.uniform(0, 16, (N_PROTOS, d)).astype(np.float32)
        else:
            protos = kmeans(Xc, N_PROTOS, rng, MAX_ITER, TOL)
        all_protos.append(protos)
    protos = np.stack(all_protos)
    magic = 0x544F5250
    out = struct.pack("<4i", magic, C, N_PROTOS, d)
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
    int C = hd[1], P = hd[2], d = hd[3];
    if (C != 10 || P != 3 || d != 64) { fprintf(stderr, "unexpected dimensions\n"); return 3; }
    long expected = 16 + (long)C * P * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                const float *proto = protos + ((long)c * P + p) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = (float)xi[j] - proto[j];
                    dist += diff * diff;
                    if (dist >= best_dist) break;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = (unsigned char)c;
                }
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```