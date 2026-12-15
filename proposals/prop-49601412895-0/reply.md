```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of discriminative prototypes per class (e.g., 3 per class = 30 total) by attracting prototypes toward same-class samples and repelling from other-class samples. For 8x8 digit images this captures local shape variations better than a single linear separator, while inference remains a simple nearest-prototype search (squared L2 distance) with far fewer prototypes than k-NN. We expect >0.97 dev accuracy at ~8000 Ir/item (beating label-linear's 0.9613 at 5059 Ir/item). Failure: accuracy ≤0.96 or Ir/item ≥15000.
```

```python
"""LVQ family for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic: fixed seed, single thread, fixed epoch order.
Exports: magic 0x4C565131, d, K, C; float32 prototypes[C*K][d]."""
import json, math, struct, sys

import numpy as np

SEED = 1
K_PER_CLASS = 3
EPOCHS = 20
LR_START = 0.3
LR_END = 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def kmeans_plusplus_init(X_class, k, rng):
    """Deterministic k-means++ initialization for one class."""
    n = X_class.shape[0]
    if n == 0:
        return np.zeros((k, X_class.shape[1]), dtype=np.float32)
    if n <= k:
        centroids = X_class[:k].astype(np.float32)
        if n < k:
            centroids[n:] = X_class[0]
        return centroids
    centroids = np.empty((k, X_class.shape[1]), dtype=np.float32)
    idx = rng.integers(n)
    centroids[0] = X_class[idx].astype(np.float32)
    dist2 = np.full(n, np.inf, dtype=np.float32)
    for c in range(1, k):
        diff = X_class - centroids[c - 1]
        d2 = (diff * diff).sum(axis=1)
        np.minimum(dist2, d2, out=dist2)
        probs = dist2 / dist2.sum()
        idx = rng.choice(n, p=probs)
        centroids[c] = X_class[idx].astype(np.float32)
    return centroids


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    rng = np.random.default_rng(SEED)

    # Initialize prototypes per class with k-means++
    proto = np.zeros((C * K_PER_CLASS, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        start = c * K_PER_CLASS
        proto[start:start + K_PER_CLASS] = kmeans_plusplus_init(Xc, K_PER_CLASS, rng)

    # LVQ training
    n = X.shape[0]
    Xf = X.astype(np.float32)
    order = np.arange(n)
    for epoch in range(EPOCHS):
        lr = LR_START * (LR_END / LR_START) ** (epoch / max(1, EPOCHS - 1))
        rng.shuffle(order)
        for idx in order:
            x = Xf[idx]
            target = y[idx]
            # Find nearest prototype
            diff = proto - x
            dist2 = (diff * diff).sum(axis=1)
            best = int(dist2.argmin())
            best_class = best // K_PER_CLASS
            if best_class == target:
                proto[best] += lr * (x - proto[best])
            else:
                proto[best] -= lr * (x - proto[best])

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    hdr = struct.pack("<4i", magic, d, K_PER_CLASS, C)
    out = hdr + proto.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* LVQ family for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class of the nearest prototype.
 * Weights format: int32 magic 0x4C565131, d, K, C; float32 prototypes[C*K][d]. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    long total_proto = (long)C * K;
    if (d < 1 || K < 1 || C < 1 || C > 256 ||
        nw != 16 + 4L * total_proto * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *proto = (const float *)(hd + 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_dist = 1e30f;
        int best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int kk = 0; kk < K; kk++) {
                const float *p = proto + ((long)c * K + kk) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = (float)xi[j] - p[j];
                    dist += diff * diff;
                }
                if (dist < best_dist) {
                    best_dist = dist;
                    best_class = c;
                }
            }
        }
        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```