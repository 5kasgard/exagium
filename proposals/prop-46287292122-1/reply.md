```hypothesis
Family: label-proto (nearest-centroid prototype classifier).
Why: Optdigits digits have distinct visual prototypes; z-scored Euclidean distance to class means is extremely fast (~640 FMA/item) and often outperforms linear models on low-res digit tasks.
Failure: If dev accuracy ≤ 0.9613 (label-linear's score), the family does not justify its slot.
```
```python
import json, struct, sys

import numpy as np

MAGIC = 0x544F5250  # "PROT" little-endian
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

    Xf = X.astype(np.float64)
    means = np.zeros(d, np.float64)
    stds = np.zeros(d, np.float64)
    Z = np.zeros_like(Xf)

    for j, t in enumerate(card["input"]["types"]):
        v = Xf[:, j]
        if t == "ordinal":
            mu = v.mean()
            sd = v.std() or 1.0
            means[j] = mu
            stds[j] = sd
            Z[:, j] = (v - mu) / sd
        else:
            means[j] = 0.0
            stds[j] = 1.0
            Z[:, j] = v

    centroids = np.zeros((C, d), dtype=np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            centroids[c] = Z[mask].mean(axis=0).astype(np.float32)

    out = struct.pack("<3i", MAGIC, d, C)
    out += means.astype("<f4").tobytes()
    out += stds.astype("<f4").tobytes()
    out += centroids.astype("<f4").tobytes()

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
    if (nw < 12 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 12 + 4L * (2L * d + (long)C * d)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *means = (const float *)(hd + 3);
    const float *stds = means + d;
    const float *centroids = stds + d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *zd = malloc(sizeof(float) * d);
    float *dists = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            zd[j] = (xi[j] - means[j]) / stds[j];
        }
        for (int c = 0; c < C; c++) {
            float dist = 0.0f;
            const float *cent = centroids + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = zd[j] - cent[j];
                dist += diff * diff;
            }
            dists[c] = dist;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dists[c] < dists[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```