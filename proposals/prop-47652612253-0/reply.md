```hypothesis
Family: label-proto (nearest centroid on per-pixel z-scored features).
Why: Optdigits digits have consistent stroke patterns per class; class-conditional means capture the prototype shape well. Z-scoring normalizes pixel intensity variations. With ~286 samples/class, centroid estimates are stable. The model has ~768 parameters (comparable to label-linear's 650) but enforces spherical decision boundaries, reducing overfitting.
Failure signal: Dev accuracy < 0.960 (below label-linear's 0.9613) would indicate class covariances are non-spherical and discriminative linear boundaries are needed.
```
```python
import json, struct, sys

import numpy as np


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

    Xf = X.astype(np.float64)
    mean = Xf.mean(axis=0)
    std = Xf.std(axis=0)
    std[std == 0] = 1.0

    Z = (Xf - mean) / std

    centroids = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            centroids[c] = Z[mask].mean(axis=0)

    # Magic 0x544F5250 = "PROT" little-endian
    out = struct.pack("<3i", 0x544F5250, d, C)
    out += mean.astype(np.float32).tobytes()
    out += std.astype(np.float32).tobytes()
    out += centroids.astype(np.float32).tobytes()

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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x544F5250) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)d * 4 * 2 + (long)C * d * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    float *mean = (float *)(wb + 12);
    float *std = mean + d;
    float *centroids = std + d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }

        float best_dist = 1e30f;
        unsigned char best_c = 0;
        for (int c = 0; c < C; c++) {
            float dist = 0.0f;
            const float *cent = centroids + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = z[j] - cent[j];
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