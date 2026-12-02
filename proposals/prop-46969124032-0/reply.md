```hypothesis
We propose label-lvq: Learning Vector Quantization with one prototype per class. LVQ learns a prototype vector for each digit in the normalized pixel space, moving prototypes toward same-class samples and away from others. This captures non-linear boundaries while keeping inference extremely cheap (10 prototypes × 64 features). It should beat label-linear (0.9613) because prototypes adapt to class-conditional structure. If dev accuracy falls below 0.96, the hypothesis is falsified.
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
EPOCHS = 50
LR_START, LR_END = 0.1, 0.01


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
    d, C = X.shape[1], card["classes"]

    rng = np.random.default_rng(SEED)

    # z-score per feature (ordinal only in this task)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)

    # initial prototypes: class means
    proto = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            proto[c] = Xn[mask].mean(axis=0)
        else:
            proto[c] = rng.normal(0, 0.01, d).astype(np.float32)

    n = Xn.shape[0]
    for epoch in range(EPOCHS):
        lr = LR_START + (LR_END - LR_START) * epoch / (EPOCHS - 1)
        order = rng.permutation(n)
        for i in order:
            x = Xn[i]
            target = y[i]
            # squared Euclidean distance to each prototype
            dists = np.sum((proto - x) ** 2, axis=1)
            best = int(np.argmin(dists))
            if best == target:
                proto[best] += lr * (x - proto[best])
            else:
                proto[best] -= lr * (x - proto[best])

    # pack: magic, d, C, mean[d], std[d], proto[C][d]
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<3i", magic, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += proto.astype("<f4").tobytes()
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
    uint32_t *hd = (uint32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = (int)hd[1], C = (int)hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 12 + (long)d * 4 * 2 + (long)C * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mean = (const float *)(hd + 3);
    const float *sd = mean + d;
    const float *proto = sd + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mean[j]) / sd[j];

        float best_dist = 1e30f; unsigned char best_class = 0;
        for (int c = 0; c < C; c++) {
            const float *pc = proto + (long)c * d;
            float dist = 0.0f;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - pc[j];
                dist += diff * diff;
            }
            if (dist < best_dist) { best_dist = dist; best_class = (unsigned char)c; }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```