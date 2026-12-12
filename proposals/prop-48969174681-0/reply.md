```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns one prototype vector per class (10×64 floats) and classifies by nearest Euclidean distance. It captures non-linear boundaries better than linear models while keeping inference extremely cheap (640 FLOPs/item). Optdigits' low-dimensional pixel space (64 ordinal features 0–16) suits prototype-based methods well; historically LVQ reaches ~97% on this dataset. If dev accuracy ≤ 0.962 (linear's 0.9613) or instructions/item ≥ 8000, the hypothesis fails.
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread. Learns one prototype per class via LVQ1.
Weights: uint32 magic 0x4C565131, d, C; float32 prototypes[C][d] (row-major)."""
import json, struct, sys

import numpy as np

SEED = 1
EPOCHS = 50
LR0 = 0.1
LR_DECAY = 0.995  # per epoch


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float32)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X.shape[1]

    rng = np.random.default_rng(SEED)

    # Initialize prototypes as class means
    proto = np.zeros((C, d), dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            proto[c] = X[mask].mean(axis=0)
        else:
            proto[c] = X.mean(axis=0)  # fallback

    n = X.shape[0]
    lr = LR0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for idx in order:
            x = X[idx]
            target = y[idx]
            # squared Euclidean distances
            dists = np.sum((proto - x) ** 2, axis=1)
            winner = int(np.argmin(dists))
            if winner == target:
                proto[winner] += lr * (x - proto[winner])
            else:
                proto[winner] -= lr * (x - proto[winner])
        lr *= LR_DECAY

    # Write weights
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<3I", magic, d, C)
    out += proto.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels 0-16). Output: 1 byte class index (argmin Euclidean distance to prototypes). */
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
    if (nw < 12 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1 || nw != 12 + 4L * C * d) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *proto = (const float *)(hd + 3);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        unsigned char best = 0;
        for (int c = 0; c < C; c++) {
            const float *pc = proto + (long)c * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - pc[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best = (unsigned char)c;
            }
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```