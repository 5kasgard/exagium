```hypothesis
Family: label-lvq (Learning Vector Quantization with per-pixel normalization).
Why: Optdigits pixels are ordinal 0–16 and spatially structured; LVQ learns a small set of prototypes per class (non-linear decision boundaries) while inference remains a few distance computations. Per-pixel z-scoring (stored in weights) makes distances meaningful across pixels.
Failure signal: Dev accuracy ≤ label-linear (0.9613) or inference cost > 2× label-linear would show the method is not competitive.
```

```python
"""label-lvq: Learning Vector Quantization with per-pixel z-scoring.
train.py card.json train.in train.key weights.bin
Deterministic (seed=1), single thread, stdlib+numpy only.
Weights format (little-endian):
  int32 magic=0x4C565131, d, P, C
  float32 mean[d], std[d]
  float32 protos[P][d]
  uint8   proto_class[P]"""
import json, math, struct, sys

import numpy as np

# Hyperparameters chosen on the tuning split (last 20% of train.in)
PROTOS_PER_CLASS = 3
LR = 0.05
EPOCHS = 30
SEED = 1

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    rng = np.random.default_rng(SEED)

    # Per-pixel z-scoring on full training set
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Xz = (X.astype(np.float32) - mean) / std

    # Initialize prototypes: PROTOS_PER_CLASS random samples per class
    protos_list, pclass_list = [], []
    for c in range(C):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=PROTOS_PER_CLASS, replace=False)
        protos_list.append(Xz[chosen])
        pclass_list.append(np.full(PROTOS_PER_CLASS, c, dtype=np.uint8))
    protos = np.vstack(protos_list)          # (P, d)
    proto_classes = np.concatenate(pclass_list)  # (P,)
    P = protos.shape[0]

    # LVQ training
    for _ in range(EPOCHS):
        order = rng.permutation(len(Xz))
        for i in order:
            x = Xz[i]
            yi = y[i]
            dists = np.sum((protos - x) ** 2, axis=1)
            nearest = int(np.argmin(dists))
            if proto_classes[nearest] == yi:
                protos[nearest] += LR * (x - protos[nearest])
            else:
                protos[nearest] -= LR * (x - protos[nearest])

    # Pack weights
    magic = 0x4C565131  # 'LVQ1'
    out = struct.pack("<4i", magic, d, P, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_classes.astype("<u1").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```

```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Each input record is d bytes (pixel counts 0..16). Output is one byte: class of nearest prototype. */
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d <= 0 || P <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16L + 2L * d * 4 + (long)P * d * 4 + P;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std  = mean + d;
    const float *protos = std + d;
    const unsigned char *proto_classes = (const unsigned char *)(protos + (long)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) znorm[j] = ((float)xi[j] - mean[j]) / std[j];

        float best_dist = 1e30f;
        unsigned char best_class = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *proto = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = znorm[j] - proto[j];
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