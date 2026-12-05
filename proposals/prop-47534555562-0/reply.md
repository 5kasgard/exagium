```hypothesis
Prototype-based classifier (label-proto): learn K=5 centroids per class via deterministic k-means.
Opdigits pixels (0..16) share scale so Euclidean distance works without normalization.
Multiple prototypes capture non-linear boundaries that linear models miss.
Inference: 50×64=3200 FLOPs/item — faster than MLP, competitive with linear.
Fails if dev accuracy < 0.965 (does not beat label-linear).
```
```python
import json, struct, sys
import numpy as np

SEED = 1
K_PER_CLASS = 5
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
    centroids = np.zeros((k, d), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dists = np.full(n, np.inf, dtype=np.float32)
        for j in range(i):
            d2 = np.sum((X - centroids[j])**2, axis=1)
            np.minimum(dists, d2, out=dists)
        probs = dists / dists.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(max_iter):
        dists = np.zeros((n, k), dtype=np.float32)
        for j in range(k):
            dists[:, j] = np.sum((X - centroids[j])**2, axis=1)
        labels = np.argmin(dists, axis=1)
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
                new_centroids[j] = X[rng.integers(n)]
        if np.allclose(centroids, new_centroids):
            break
        centroids = new_centroids
    return centroids

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    all_proto, all_lbl = [], []
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) == 0:
            continue
        k = min(K_PER_CLASS, len(Xc))
        cents = kmeans(Xc, k, rng, MAX_ITER)
        all_proto.append(cents)
        all_lbl.extend([c] * k)
    prototypes = np.vstack(all_proto).astype(np.float32)
    labels = np.array(all_lbl, dtype=np.uint8)
    P = prototypes.shape[0]
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, P, C)
    out += prototypes.astype("<f4").tobytes()
    out += labels.astype("<u1").tobytes()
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * (long)P * d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *prototypes = (const float *)(hd + 4);
    const unsigned char *labels = (const unsigned char *)(prototypes + (long)P * d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dists = malloc(sizeof(float) * P);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < P; p++)
            if (dists[p] < dists[best_p]) best_p = p;
        unsigned char best = labels[best_p];
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```