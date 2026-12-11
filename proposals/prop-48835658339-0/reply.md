```hypothesis
Family: label-lvq (Learning Vector Quantization). 3 prototypes per class (30 total) on per-pixel z-scored features.
Why: Optdigits has clustered classes; LVQ learns non-linear boundaries via multiple prototypes per class while keeping inference to ~30*64=1920 FLOPs/item (vs label-linear's ~640). Deterministic LVQ with fixed seed, linear LR decay.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or Ir/item > 15000 (exceeds efficient range).
```
```python
import json, struct, sys

import numpy as np

K = 3
LR = 0.05
EPOCHS = 50
SEED = 42


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])

    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)

    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d).astype(np.float32)
    y = np.array([r[0] for r in y_bytes], dtype=np.int32)

    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Xz = (X - mean) / std

    rng = np.random.default_rng(SEED)

    prototypes = np.zeros((C * K, d), dtype=np.float32)
    proto_labels = np.zeros(C * K, dtype=np.int32)

    for c in range(C):
        class_idx = np.where(y == c)[0]
        if len(class_idx) >= K:
            chosen = rng.choice(class_idx, size=K, replace=False)
        else:
            chosen = rng.choice(class_idx, size=K, replace=True)
        prototypes[c * K:(c + 1) * K] = Xz[chosen]
        proto_labels[c * K:(c + 1) * K] = c

    indices = np.arange(n)
    for epoch in range(EPOCHS):
        rng.shuffle(indices)
        lr = LR * (1.0 - epoch / EPOCHS)
        for idx in indices:
            x = Xz[idx]
            target = y[idx]
            diffs = prototypes - x
            dists = np.sum(diffs * diffs, axis=1)
            nearest = np.argmin(dists)
            if proto_labels[nearest] == target:
                prototypes[nearest] += lr * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= lr * (x - prototypes[nearest])

    proto_norms = np.sum(prototypes * prototypes, axis=1).astype(np.float32)

    magic = 0x4C565131
    out = struct.pack("<4i", magic, d, K, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    out += proto_norms.astype("<f4").tobytes()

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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], K = hd[2], C = hd[3];
    if (d != 64 || C != 10 || K != 3) { fprintf(stderr, "unexpected dims\n"); return 3; }
    int P = C * K;
    long expected = 16 + 4L * (d * 2 + (long)P * d + P);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *prototypes = std + d;
    const float *proto_norms = prototypes + (long)P * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float sum_z2 = 0.0f;
        for (int j = 0; j < d; j++) {
            float val = (xi[j] - mean[j]) / std[j];
            z[j] = val;
            sum_z2 += val * val;
        }

        float best_dist = 1e30f;
        int best_class = 0;
        for (int p = 0; p < P; p++) {
            const float *proto = prototypes + (long)p * d;
            float dot = 0.0f;
            for (int j = 0; j < d; j++) dot += z[j] * proto[j];
            float dist = sum_z2 - 2.0f * dot + proto_norms[p];
            if (dist < best_dist) {
                best_dist = dist;
                best_class = p / K;
            }
        }

        unsigned char out = (unsigned char)best_class;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```