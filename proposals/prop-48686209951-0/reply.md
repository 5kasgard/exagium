```hypothesis
Family: label-proto (Learning Vector Quantization with 3 prototypes/class).
Why: Optdigits has local spatial structure; prototypes capture nonlinear boundaries better than linear while inference stays fast (30×64 MACs). LVQ refines k-means centers for discrimination.
Failure: If dev accuracy ≤ 0.965 or Ir/item > 20000, the family doesn't beat label-linear on accuracy/cost.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
LVQ_EPOCHS = 10
LVQ_LR_START = 0.1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(X, k, rng):
    n, d = X.shape
    centroids = np.zeros((k, d), np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    for i in range(1, k):
        dist2 = np.min(np.sum((X[:, None] - centroids[:i])**2, axis=2), axis=1)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(20):
        dist2 = np.sum((X[:, None] - centroids)**2, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        for dim in range(d):
            new_centroids[:, dim] = np.bincount(assign, weights=X[:, dim], minlength=k)
        counts = np.bincount(assign, minlength=k)
        mask = counts > 0
        new_centroids[mask] /= counts[mask, None]
        empty = ~mask
        if np.any(empty):
            idxs = rng.integers(n, size=np.sum(empty))
            new_centroids[empty] = X[idxs]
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
    rng = np.random.default_rng(SEED)
    
    X = X_bytes.astype(np.float32)
    
    protos = []
    proto_classes = []
    for c in range(C):
        mask = (y == c)
        if np.sum(mask) == 0:
            continue
        Xc = X[mask]
        centroids = kmeans_class(Xc, PROTOS_PER_CLASS, rng)
        protos.append(centroids)
        proto_classes.extend([c] * PROTOS_PER_CLASS)
    protos = np.vstack(protos)
    proto_classes = np.array(proto_classes, np.int64)
    P = protos.shape[0]
    
    n = X.shape[0]
    for epoch in range(LVQ_EPOCHS):
        lr = LVQ_LR_START * (1.0 - epoch / LVQ_EPOCHS)
        order = rng.permutation(n)
        for idx in order:
            x = X[idx]
            y_true = y[idx]
            diff = protos - x
            dist2 = np.sum(diff * diff, axis=1)
            nearest = np.argmin(dist2)
            if proto_classes[nearest] == y_true:
                protos[nearest] += lr * diff[nearest]
            else:
                protos[nearest] -= lr * diff[nearest]
    
    magic = 0x50524F54
    out = struct.pack("<4i", magic, P, d, C)
    out += protos.astype("<f4").tobytes()
    out += proto_classes.astype("<u1").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x50524F54) { fprintf(stderr, "bad weights\n"); return 3; }
    int P = hd[1], d = hd[2], C = hd[3];
    if (P <= 0 || d != 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *protos = (float *)(wb + 16);
    unsigned char *proto_classes = wb + 16 + (long)P * d * 4;
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            float *proto = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = proto[j] - (float)xi[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_class = proto_classes[p];
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```