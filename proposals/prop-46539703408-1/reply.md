```hypothesis
Family: label-proto (prototype-based classifier with per-class k-means).
Why: Optdigits has distinct stroke patterns per digit; prototypes capture non-linear boundaries better than linear models.
With 16 prototypes/class (160 total), inference is ~10k FMAs/item (fast), and accuracy should exceed label-linear's 0.9613.
Failure: If dev accuracy ≤ 0.9613 or Ir/item > 15000, the family doesn't meet goals.
```

```python
"""label-proto: Prototype-based classifier with per-class k-means.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. M=16 prototypes per class via k-means++.
Weights: int32 magic 0x544F5250, d, M, C; float32 proto[C*M][d], bias[C*M]."""
import json, struct, sys
import numpy as np

M = 16
SEED = 1
MAX_ITER = 100
TOL = 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans(X, k, rng):
    """X: (n, d) float32, return centroids (k, d) float32."""
    n, d = X.shape
    centroids = np.empty((k, d), np.float32)
    idx = rng.integers(n)
    centroids[0] = X[idx]
    dist2 = np.full(n, np.inf, np.float32)
    for i in range(1, k):
        diff = X - centroids[i-1:i]
        d2 = np.sum(diff * diff, axis=1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[i] = X[idx]
    for _ in range(MAX_ITER):
        diff = X[:, None, :] - centroids[None, :, :]
        dist2 = np.sum(diff * diff, axis=2)
        assign = np.argmin(dist2, axis=1)
        new_centroids = np.zeros_like(centroids)
        counts = np.zeros(k, np.int32)
        for j in range(n):
            c = assign[j]
            new_centroids[c] += X[j]
            counts[c] += 1
        for c in range(k):
            if counts[c] > 0:
                new_centroids[c] /= counts[c]
            else:
                new_centroids[c] = centroids[c]
        shift = np.sqrt(np.sum((new_centroids - centroids) ** 2))
        centroids = new_centroids
        if shift < TOL:
            break
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    Xf = X.astype(np.float32)
    all_proto = []
    for c in range(C):
        Xc = Xf[y == c]
        if len(Xc) == 0:
            proto = np.zeros((M, d), np.float32)
        elif len(Xc) <= M:
            proto = np.zeros((M, d), np.float32)
            proto[:len(Xc)] = Xc
            rng.shuffle(proto)
        else:
            proto = kmeans(Xc, M, rng)
        all_proto.append(proto)
    proto = np.vstack(all_proto)
    bias = -0.5 * np.sum(proto * proto, axis=1).astype(np.float32)
    magic = 0x544F5250
    out = struct.pack("<4i", magic, d, M, C)
    out += proto.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-proto: Prototype classifier. ./infer weights.bin in.rec N
 * Input: d bytes per record. Output: one byte class (argmax over prototypes). */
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
    int d = hd[1], M = hd[2], C = hd[3];
    if (C < 1 || C > 256 || M < 1 || M > 256 || d < 1 || d > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    int PM = C * M;
    long expected = 16 + 4L * PM * (d + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *proto = (const float *)(hd + 4);
    const float *bias = proto + (long)PM * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xfloat = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xfloat[j] = (float)xi[j];
        float best_score = -1e30f;
        int best_idx = 0;
        for (int p = 0; p < PM; p++) {
            const float *w = proto + (long)p * d;
            float score = bias[p];
            for (int j = 0; j < d; j++) score += xfloat[j] * w[j];
            if (score > best_score) {
                best_score = score;
                best_idx = p;
            }
        }
        unsigned char cls = (unsigned char)(best_idx / M);
        put_rec(stdout, &cls, 1);
    }
    free(xfloat);
    free(x);
    return 0;
}
```