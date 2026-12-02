```hypothesis
family: label-lvq
reason: LVQ learns a small set of prototypes per class (3/class=30 total) on z-scored 8×8 pixels; it captures non-linear boundaries with near-linear inference cost (30×64 multiply-adds). Optdigits' ordinal pixel features and moderate size suit prototype methods well.
failure: dev accuracy ≤ 0.960 or Ir/item ≥ 6000 (worse than label-linear on both axes).
```
```python
import json, struct, sys
import numpy as np

SEED = 1
N_PROTO_PER_CLASS = 3
EPOCHS = 30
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
    d = X.shape[1]
    C = card["classes"]
    n = X.shape[0]
    rng = np.random.default_rng(SEED)

    # Standardize features
    mu = X.mean(axis=0).astype(np.float32)
    sd = X.std(axis=0).astype(np.float32)
    sd[sd == 0] = 1.0
    Z = ((X - mu) / sd).astype(np.float32)

    # Initialize prototypes: 3 per class from training data
    prototypes = []
    proto_classes = []
    for c in range(C):
        idx = np.where(y == c)[0]
        chosen = rng.choice(idx, size=N_PROTO_PER_CLASS, replace=False)
        for i in chosen:
            prototypes.append(Z[i].copy())
            proto_classes.append(c)
    prototypes = np.array(prototypes, dtype=np.float32)  # (n_proto, d)
    proto_classes = np.array(proto_classes, dtype=np.uint8)
    n_proto = len(prototypes)

    # LVQ training
    for epoch in range(EPOCHS):
        lr = LR_START * (1 - epoch / EPOCHS) + LR_END * (epoch / EPOCHS)
        order = rng.permutation(n)
        for i in order:
            z = Z[i]
            target = y[i]
            diffs = prototypes - z
            dists = np.sum(diffs * diffs, axis=1)
            best = np.argmin(dists)
            if proto_classes[best] == target:
                prototypes[best] += lr * (z - prototypes[best])
            else:
                prototypes[best] -= lr * (z - prototypes[best])

    # Pack weights: magic, d, n_proto, C; mu[d], sd[d], proto[n_proto*d], proto_class[n_proto]
    magic = 0x4C565131  # 'LVQ1'
    out = struct.pack("<4i", magic, d, n_proto, C)
    out += mu.tobytes()
    out += sd.tobytes()
    out += prototypes.tobytes()
    out += proto_classes.tobytes()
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
    unsigned char *w = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)w;
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], n_proto = hd[2], C = hd[3];
    if (d != 64 || n_proto <= 0 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L*d + 4L*d + 4L*n_proto*d + n_proto;
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mu = (float *)(w + 16);
    float *sd = mu + d;
    float *proto = sd + d;
    unsigned char *proto_class = (unsigned char *)(proto + (long)n_proto * d);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(d * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];
        float best_dist = 1e30f; int best_idx = 0;
        for (int p = 0; p < n_proto; p++) {
            float dist = 0.0f; const float *pr = proto + (long)p * d;
            for (int j = 0; j < d; j++) { float diff = z[j] - pr[j]; dist += diff * diff; }
            if (dist < best_dist) { best_dist = dist; best_idx = p; }
        }
        unsigned char pred = proto_class[best_idx];
        put_rec(stdout, &pred, 1);
    }
    return 0;
}
```