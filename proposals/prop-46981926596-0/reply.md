```hypothesis
Family: label-centroid (nearest centroid classifier). Each class is represented by its mean 64-d pixel vector; inference picks the class with minimum squared L2 distance. Optdigits digits have clear prototype shapes, so centroids should capture class centers well. This uses no hyperparameters, trains in one pass, and inference is ~640 FLOPs/item (10×64). If dev accuracy < 0.95, class distributions overlap too much for simple prototypes.
```
```python
"""Nearest centroid classifier for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib+numpy only.
Weights format: magic(0x43454E54), d, C, then C*d float32 centroids (row-major)."""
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
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)

    centroids = np.zeros((C, d), dtype=np.float32)
    counts = np.zeros(C, dtype=np.int64)
    for xi, yi in zip(X, y):
        centroids[yi] += xi
        counts[yi] += 1
    for c in range(C):
        if counts[c] > 0:
            centroids[c] /= counts[c]

    magic = 0x43454E54  # "CENT"
    out = struct.pack("<3i", magic, d, C)
    out += centroids.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)

if __name__ == "__main__":
    main()
```
```c
/* Nearest centroid classifier: ./infer weights.bin in.rec N
 * Input record: d bytes. Output: 1 byte class index (argmin squared L2 distance). */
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
    if (nw < 12 || hd[0] != 0x43454E54) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1 || nw != 12 + 4L * (long)C * d) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *centroids = (const float *)(hd + 3);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dist = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            const float *cen = centroids + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - cen[j];
                sum += diff * diff;
            }
            dist[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dist[c] < dist[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```