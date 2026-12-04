```hypothesis
Family: label-proto (prototype classifier). For 8x8 digit images, a small set of learned prototypes per class (k=3) captures intra-class visual variability better than a single linear boundary, while inference stays ultra-fast (only 30×64 multiply-adds per item). If dev accuracy ≤ 0.9613 (label-linear), the hypothesis fails.
```
```python
"""Prototype classifier for label tasks with fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Learns k prototypes per class via k-means."""
import json, struct, sys
import numpy as np

K_PER_CLASS = 3
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def kmeans_per_class(X, y, C, k, rng):
    """Return prototypes array of shape (C*k, d)"""
    d = X.shape[1]
    protos = np.zeros((C * k, d), dtype=np.float32)
    for c in range(C):
        Xc = X[y == c].astype(np.float32)
        if len(Xc) == 0:
            protos[c*k:(c+1)*k] = 0
            continue
        # k-means++ initialization
        idx = rng.integers(len(Xc))
        cents = [Xc[idx]]
        for _ in range(1, k):
            dists = np.min(np.sum((Xc[:, None] - np.array(cents))**2, axis=2), axis=1)
            probs = dists / dists.sum()
            idx = rng.choice(len(Xc), p=probs)
            cents.append(Xc[idx])
        cents = np.array(cents, dtype=np.float32)
        # Lloyd iterations
        for _ in range(20):
            dists = np.sum((Xc[:, None] - cents)**2, axis=2)
            assign = np.argmin(dists, axis=1)
            new_cents = np.zeros_like(cents)
            counts = np.zeros(k, dtype=np.int32)
            for i, a in enumerate(assign):
                new_cents[a] += Xc[i]
                counts[a] += 1
            for j in range(k):
                if counts[j] > 0:
                    new_cents[j] /= counts[j]
                else:
                    new_cents[j] = cents[j]
            if np.allclose(cents, new_cents):
                cents = new_cents
                break
            cents = new_cents
        protos[c*k:(c+1)*k] = cents
    return protos

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    rng = np.random.default_rng(SEED)
    protos = kmeans_per_class(X, y, C, K_PER_CLASS, rng)  # (C*k, d)
    # weights: magic, d, K_PER_CLASS, C, then protos as float32 (C*k*d)
    magic = 0x50524F54  # "PROT"
    out = struct.pack("<4i", magic, d, K_PER_CLASS, C)
    out += protos.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Prototype classifier: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the class of nearest prototype. */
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
    if (C < 1 || C > 256 || K < 1 || d < 1 || nw != 16 + 4L * (long)C * K * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *protos = (const float *)(hd + 4);  // [C*K][d]
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xbuf = malloc(sizeof(float) * d);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xbuf[j] = (float)xi[j];
        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            for (int p = 0; p < K; p++) {
                const float *proto = protos + ((long)c * K + p) * d;
                float dist = 0.0f;
                for (int j = 0; j < d; j++) {
                    float diff = xbuf[j] - proto[j];
                    dist += diff * diff;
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