```hypothesis
label-lvq: Learning Vector Quantization with 3 prototypes per class (30 total) on z-scored pixels.
Why: Optdigits 8x8 images have non-linear class boundaries; LVQ learns prototype vectors per class,
capturing local structure with far fewer parameters than k-NN and lower latency than MLP (no matmul).
The 30 prototypes (7.5 KB) fit in L1 cache, yielding very low inference cost. Fixed-seed initialization
and deterministic LVQ1 updates ensure reproducibility.
Failure signal: dev accuracy ≤ 0.962 (linear's 0.9613) or CPU cost ≥ 5000 Ir/item (linear's 5058).
```
```python
"""label-lvq: Learning Vector Quantization for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy only."""
import json, math, struct, sys

import numpy as np

SEED = 1
PROTOS_PER_CLASS = 3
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
    n, d = X.shape
    C = card["classes"]

    # z-score per feature (ordinal)
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Xn = ((X - mu) / sd).astype(np.float32)

    rng = np.random.default_rng(SEED)

    # Initialize prototypes: 3 per class, picked from class examples (shuffled)
    protos = []
    proto_cls = []
    for c in range(C):
        idx = np.where(y == c)[0]
        if len(idx) == 0:
            continue
        rng.shuffle(idx)
        for i in range(min(PROTOS_PER_CLASS, len(idx))):
            protos.append(Xn[idx[i]].copy())
            proto_cls.append(c)
    protos = np.array(protos, dtype=np.float32)  # (P, d)
    proto_cls = np.array(proto_cls, dtype=np.uint8)
    P = protos.shape[0]

    # LVQ1 training
    for ep in range(EPOCHS):
        lr = LR_START - (LR_START - LR_END) * ep / (EPOCHS - 1)
        order = rng.permutation(n)
        for idx in order:
            x = Xn[idx]
            # squared Euclidean distance to all prototypes
            diff = protos - x
            dist2 = np.sum(diff * diff, axis=1)
            nearest = int(np.argmin(dist2))
            if proto_cls[nearest] == y[idx]:
                protos[nearest] += lr * (x - protos[nearest])
            else:
                protos[nearest] -= lr * (x - protos[nearest])

    # Pack weights: magic, P, d, C, mu[d], sd[d], protos[P*d], proto_cls[P]
    magic = 0x4C565131  # "LVQ1"
    out = struct.pack("<4i", magic, P, d, C)
    out += mu.astype("<f4").tobytes()
    out += sd.astype("<f4").tobytes()
    out += protos.astype("<f4").tobytes()
    out += proto_cls.tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lvq inference: ./infer weights.bin in.rec N
 * Input record: d bytes (pixels). Output record: 1 byte (class). */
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
    if (magic != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t P = *(int32_t *)(wb + 4);
    int32_t d = *(int32_t *)(wb + 8);
    int32_t C = *(int32_t *)(wb + 12);
    if (d != 64 || C != 10 || P <= 0 || P > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    size_t expected = 16 + (size_t)d * 4 * 2 + (size_t)P * d * 4 + P;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *mu = (const float *)(wb + 16);
    const float *sd = mu + d;
    const float *protos = (const float *)(sd + d);
    const unsigned char *proto_cls = (const unsigned char *)(protos + (size_t)P * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xn = malloc(sizeof(float) * d);
    float *dists = malloc(sizeof(float) * P);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xn[j] = (xi[j] - mu[j]) / sd[j];
        for (int p = 0; p < P; p++) {
            float sum = 0.0f;
            const float *pr = protos + (size_t)p * d;
            for (int j = 0; j < d; j++) {
                float diff = xn[j] - pr[j];
                sum += diff * diff;
            }
            dists[p] = sum;
        }
        unsigned char best_cls = proto_cls[0];
        float best_dist = dists[0];
        for (int p = 1; p < P; p++) {
            if (dists[p] < best_dist) {
                best_dist = dists[p];
                best_cls = proto_cls[p];
            }
        }
        put_rec(stdout, &best_cls, 1);
    }
    return 0;
}
```