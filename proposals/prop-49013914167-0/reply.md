```hypothesis
Family: label-lvq (Learning Vector Quantization). Optdigits has non-linear class boundaries; LVQ learns one prototype per class in z-scored pixel space, forming a Voronoi tessellation that captures non-linearities better than linear logistic regression. Inference computes 10 squared Euclidean distances (64-dim), cost similar to label-linear's 640 table lookups. Expected to beat 0.9613 accuracy at comparable speed. Failure if dev accuracy < 0.9613 or instructions/item > 6000.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
LR_INIT = 0.1
EPOCHS = 50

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

    mean = X.mean(axis=0).astype(np.float32)
    std = X.std(axis=0).astype(np.float32)
    std[std == 0] = 1.0
    Z = ((X - mean) / std).astype(np.float32)

    prototypes = np.zeros((C, d), dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            prototypes[c] = Z[mask].mean(axis=0)

    rng = np.random.default_rng(SEED)
    n = Z.shape[0]
    for epoch in range(EPOCHS):
        lr = LR_INIT * (1.0 - epoch / EPOCHS)
        order = rng.permutation(n)
        for idx in order:
            z = Z[idx]
            target = int(y[idx])
            diffs = prototypes - z
            dists = np.sum(diffs * diffs, axis=1)
            best = int(np.argmin(dists))
            if best == target:
                prototypes[best] += lr * (z - prototypes[best])
            else:
                prototypes[best] -= lr * (z - prototypes[best])

    K = 1
    magic = 0x4C565131
    out = struct.pack("<4i", magic, d, C, K)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += prototypes.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int d = hd[1], C = hd[2], K = hd[3];
    if (d != 64 || C != 10 || K != 1 || nw != 16 + 4L * (2L * d + (long)C * K * d)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mean = (const float *)(hd + 4);
    const float *std = mean + d;
    const float *prototypes = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    float dists[10];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mean[j]) / std[j];
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            const float *proto = prototypes + c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - proto[j];
                sum += diff * diff;
            }
            dists[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dists[c] < dists[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```