```hypothesis
Family: label-lvq (Learning Vector Quantization). Learns 5 prototypes per class (50 total) via competitive LVQ updates on z-scored pixels. Should beat label-linear (0.961) by capturing non-linear boundaries with minimal prototypes. Inference: ~3200 FLOPs/item (50*64), comparable to linear's ~5k instructions. Failure: dev accuracy ≤ 0.961 or instructions > 8000/item.
```
```python
import json, math, struct, sys

import numpy as np

PROTOS_PER_CLASS = 5
SEED = 1
EPOCHS = 100
SAMPLES = 600000
INIT_LR = 0.1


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
    C = card["classes"]
    d = X.shape[1]
    n = X.shape[0]

    rng = np.random.default_rng(SEED)

    # Normalize features
    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X.astype(np.float32) - mean) / std).astype(np.float32)

    # Initialize prototypes: PROTOS_PER_CLASS per class
    protos = []
    proto_labels = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        chosen = rng.choice(idx, size=min(PROTOS_PER_CLASS, len(idx)), replace=False)
        for i in chosen:
            protos.append(Z[i].copy())
            proto_labels.append(c)
    protos = np.array(protos, dtype=np.float32)  # (P, d)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    P = protos.shape[0]

    # LVQ training
    max_epochs = min(EPOCHS, math.ceil(SAMPLES / n))
    for epoch in range(max_epochs):
        lr = INIT_LR * (1.0 - epoch / max_epochs)
        order = rng.permutation(n)
        for i in order:
            z = Z[i]
            target = y[i]
            # Find nearest prototype
            dists = np.sum((protos - z) ** 2, axis=1)
            winner = np.argmin(dists)
            winner_label = proto_labels[winner]
            if winner_label == target:
                protos[winner] += lr * (z - protos[winner])
            else:
                protos[winner] -= lr * (z - protos[winner])

    # Write weights: magic, d, P, C; mean[d]; std[d]; protos[P][d]; labels[P]
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, d, P, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_labels.astype("<u1").tobytes()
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
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], P = hd[2], C = hd[3];
    if (d != 64 || C != 10 || P <= 0) { fprintf(stderr, "bad dims\n"); return 3; }
    long expected = 16 + 4L * d * 2 + 4L * P * d + P;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mean = (float *)(wb + 16);
    float *std = mean + d;
    float *protos = (float *)(wb + 16 + 8 * d);
    unsigned char *proto_labels = wb + 16 + 8 * d + 4 * P * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *znorm = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            znorm[j] = (xi[j] - mean[j]) / std[j];
        }
        float best_dist = 1e30f;
        unsigned char best_label = 0;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *proto = protos + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = znorm[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_label = proto_labels[p];
            }
        }
        put_rec(stdout, &best_label, 1);
    }
    return 0;
}
```