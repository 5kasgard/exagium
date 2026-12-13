```hypothesis
Prototype-based classifier (per-class k-means centroids). Optdigits classes have distinct visual prototypes; a small set of centroids per class captures intra-class variation (writing styles) better than a single linear decision boundary. With K=3 centroids/class (30 total), inference is ~30*64=1920 multiply-adds — cheaper than label-linear's 64*10=640 weight accesses plus bias, while modeling non-linear boundaries. Fails if class clusters overlap heavily in pixel space or if k-means converges to poor local optima.
```

```python
import json, math, struct, sys

import numpy as np

K = 3          # centroids per class
SEED = 1
MAX_ITER = 50

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_class(Xc, K, rng):
    """Deterministic k-means++ on one class's data."""
    n = Xc.shape[0]
    if n <= K:
        cents = Xc.astype(np.float32)
        if n < K:
            cents = np.vstack([cents, rng.uniform(0, 16, (K - n, Xc.shape[1])).astype(np.float32)])
        return cents
    # k-means++ init
    cents = np.empty((K, Xc.shape[1]), np.float32)
    idx = rng.integers(n)
    cents[0] = Xc[idx]
    dist2 = np.full(n, np.inf, np.float32)
    for k in range(1, K):
        d = np.sum((Xc - cents[k-1])**2, axis=1)
        np.minimum(dist2, d, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        cents[k] = Xc[idx]
    # Lloyd iterations
    for _ in range(MAX_ITER):
        # assign
        diff = Xc[:, None, :] - cents[None, :, :]   # (n, K, d)
        d2 = np.sum(diff**2, axis=2)
        assign = np.argmin(d2, axis=1)
        # update
        new_cents = np.zeros_like(cents)
        counts = np.zeros(K, np.int32)
        for i in range(n):
            a = assign[i]
            new_cents[a] += Xc[i]
            counts[a] += 1
        for k in range(K):
            if counts[k] > 0:
                new_cents[k] /= counts[k]
            else:
                new_cents[k] = rng.uniform(0, 16, Xc.shape[1])
        if np.allclose(cents, new_cents):
            cents = new_cents
            break
        cents = new_cents
    return cents

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)

    centroids = []
    cent_classes = []
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        cents = kmeans_class(Xc, K, rng)
        centroids.append(cents)
        cent_classes.extend([c] * K)

    centroids = np.vstack(centroids).astype(np.float32)   # (K*C, d)
    cent_classes = np.array(cent_classes, dtype=np.uint8) # (K*C,)

    # weights: magic, d, K, C, centroids[K*C][d], cent_classes[K*C]
    magic = 0x50524F54  # 'PROT'
    out = struct.pack("<4i", magic, d, K, C)
    out += centroids.astype("<f4").tobytes()
    out += cent_classes.tobytes()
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
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x50524F54) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    int K = wb[8] | wb[9] << 8 | wb[10] << 16 | wb[11] << 24;
    int C = wb[12] | wb[13] << 8 | wb[14] << 16 | wb[15] << 24;
    int P = K * C;
    long expect = 16 + (long)P * d * 4 + P;
    if (nw != expect) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expect); return 3; }
    const float *cents = (const float *)(wb + 16);
    const unsigned char *cclass = wb + 16 + (long)P * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int p = 0; p < P; p++) {
            const float *cp = cents + (long)p * d;
            float sum = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xi[j] - cp[j];
                sum += diff * diff;
            }
            dist[p] = sum;
        }
        int best_p = 0;
        for (int p = 1; p < P; p++) if (dist[p] < dist[best_p]) best_p = p;
        unsigned char pred = cclass[best_p];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```