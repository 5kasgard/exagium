```hypothesis
label-lvq: Learning Vector Quantization with one prototype per class in z-scored pixel space.
LVQ adapts prototypes discriminatively, capturing non-linear boundaries logistic regression misses.
Inference: 10 prototypes × 64 dims (≈1280 ops), similar cost to label-linear.
Expected dev accuracy > 0.9613; failure if ≤ label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
EPOCHS = 20
ALPHA_START = 0.1
ALPHA_END = 0.01

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]

    X = X_bytes.astype(np.float32)
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    inv_std = 1.0 / std

    Z = (X - mean) * inv_std

    proto = np.zeros((C, d), dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            proto[c] = Z[mask].mean(axis=0)
        else:
            proto[c] = Z.mean(axis=0)

    rng = np.random.default_rng(SEED)
    n = Z.shape[0]

    for epoch in range(EPOCHS):
        alpha = ALPHA_START * (ALPHA_END / ALPHA_START) ** (epoch / (EPOCHS - 1)) if EPOCHS > 1 else ALPHA_START
        order = rng.permutation(n)
        for idx in order:
            z = Z[idx]
            dists = np.sum((proto - z) ** 2, axis=1)
            nearest = np.argmin(dists)
            if nearest == y[idx]:
                proto[nearest] += alpha * (z - proto[nearest])
            else:
                proto[nearest] -= alpha * (z - proto[nearest])

    MAGIC = 0x4C565131
    P = 1
    out = struct.pack("<4i", MAGIC, d, C, P)
    out += mean.astype("<f4").tobytes()
    out += inv_std.astype("<f4").tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x4C565131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], P = hd[3];
    if (d != 64 || C != 10 || P != 1) { fprintf(stderr, "unexpected dims\n"); return 3; }
    long expected = 16 + (long)d * 4 * 2 + (long)C * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(hd + 4);
    float *inv_std = mean + d;
    float *proto = inv_std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float z[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        float best_dist = 1e30f;
        unsigned char best_c = 0;
        for (int c = 0; c < C; c++) {
            float dist = 0.0f;
            float *pc = proto + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - pc[j];
                dist += diff * diff;
            }
            if (dist < best_dist) {
                best_dist = dist;
                best_c = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_c, 1);
    }
    return 0;
}
```