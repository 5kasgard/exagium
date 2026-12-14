```hypothesis
Prototype-based classifier (label-proto): learn 3 centroids per class via k-means (fixed seed), classify by nearest centroid (L2). Captures non-linear class structure like kNN but with O(1) inference (30 centroids × 64 dims). Should exceed label-linear (0.961) and approach kNN (0.972) at far lower cost. Fails if digits aren't clusterable per class (unlikely for optdigits).
```

```python
"""Prototype family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Learns P=3 prototypes per class via k-means (deterministic, seed=1).
Weights: magic 0x544F5250, int32 d,P,C; float32 prototypes[C][P][d]."""
import json, struct, sys
import numpy as np

P = 3
SEED = 1
MAX_ITER = 100

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans(X, k, rng):
    """Deterministic k-means++ initialization, then Lloyd's algorithm."""
    n = X.shape[0]
    if n <= k:
        cents = X[:k].copy()
        if n < k:
            cents = np.vstack([cents, rng.uniform(0, 16, (k - n, X.shape[1]))])
        return cents
    cents = np.empty((k, X.shape[1]), dtype=np.float32)
    idx = rng.integers(n)
    cents[0] = X[idx]
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for i in range(1, k):
        d = ((X - cents[i-1])**2).sum(axis=1)
        np.minimum(dist2, d, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[i] = X[idx]
    for _ in range(MAX_ITER):
        d2 = ((X[:, None, :] - cents[None, :, :])**2).sum(axis=2)
        assign = d2.argmin(axis=1)
        new_cents = np.zeros_like(cents)
        counts = np.zeros(k, dtype=np.int32)
        for j in range(n):
            c = assign[j]
            new_cents[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c]:
                new_cents[c] /= counts[c]
            else:
                new_cents[c] = cents[c]
        if np.allclose(new_cents, cents):
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    protos = np.zeros((C, P, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        protos[c] = kmeans(Xc, P, rng)
    magic = 0x544F5250  # 'PROT'
    out = struct.pack("<4i", magic, d, P, C) + protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* Prototype family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, class of nearest prototype (L2). */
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
    int d = hd[1], P = hd[2], C = hd[3];
    if (C < 1 || C > 256 || P < 1 || d != 64 || nw != 16 + 4L * C * P * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * C * P);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                float sum = 0.0f;
                const float *pc = protos + ((c * P + p) * d);
                for (int j = 0; j < d; j++) {
                    float diff = (float)xi[j] - pc[j];
                    sum += diff * diff;
                }
                dist[c * P + p] = sum;
            }
        }
        unsigned char best_c = 0;
        float best_d = dist[0];
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < P; p++) {
                float dval = dist[c * P + p];
                if (dval < best_d) { best_d = dval; best_c = (unsigned char)c; }
            }
        }
        put_rec(stdout, &best_c, 1);
    }
    return 0;
}
```