```hypothesis
Family: label-lvq (Learning Vector Quantization). LVQ learns a small set of prototypes per class (2 per class, 20 total) to model non-linear decision boundaries. On optdigits, prototype-based classifiers often exceed linear accuracy while keeping inference cheap: 20×64=1280 multiply-adds per item (~2× label-linear). If dev accuracy ≤ 0.9613 or instructions per item exceed ~10000, the approach does not meet the goal.
```

```python
import json, struct, sys
import numpy as np

SEED = 1
P_PER_CLASS = 2
EPOCHS = 10
LR_INIT = 0.1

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
    perm = rng.permutation(n)
    X = X[perm]
    y = y[perm]

    prototypes = []
    proto_labels = []
    for c in range(C):
        mask = (y == c)
        Xc = X[mask]
        if len(Xc) < P_PER_CLASS:
            idx = np.arange(P_PER_CLASS) % len(Xc)
        else:
            idx = np.arange(P_PER_CLASS)
        for i in idx:
            prototypes.append(Xc[i].astype(np.float32))
            proto_labels.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)
    proto_labels = np.array(proto_labels, dtype=np.uint8)
    P = prototypes.shape[0]

    lr = LR_INIT
    for epoch in range(EPOCHS):
        epoch_rng = np.random.default_rng(SEED + epoch + 1)
        order = epoch_rng.permutation(n)
        for i in order:
            x = X[i].astype(np.float32)
            target = y[i]
            diff = prototypes - x
            dist = np.sum(diff * diff, axis=1)
            nearest = np.argmin(dist)
            if proto_labels[nearest] == target:
                prototypes[nearest] += lr * (x - prototypes[nearest])
            else:
                prototypes[nearest] -= lr * (x - prototypes[nearest])
        lr *= 0.9

    magic = 0x4C565131
    out = struct.pack("<4i", magic, P, d, C)
    for p in range(P):
        out += prototypes[p].tobytes()
        out += struct.pack("<B", proto_labels[p])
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
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C565131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int P = hd[1], d = hd[2], C = hd[3];
    if (P <= 0 || d != 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)P * (d * 4 + 1);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *prototypes = (float *)(wb + 16);
    unsigned char *proto_labels = wb + 16 + (long)P * d * 4;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        float best_dist = 1e30f;
        int best_idx = -1;
        for (int p = 0; p < P; p++) {
            float dist = 0.0f;
            const float *proto = prototypes + (long)p * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - proto[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_idx = p;
            }
        }
        unsigned char out = proto_labels[best_idx];
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```