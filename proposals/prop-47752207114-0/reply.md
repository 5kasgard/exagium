```hypothesis
Prototype-based classifier (nearest centroid with LVQ refinement). Optdigits digits have distinct visual prototypes; class means initialize well and LVQ sharpens boundaries. Expected >97% dev accuracy at ~2x label-linear latency. Failure: accuracy ≤96.5% or cost >3x label-linear.
```
```python
import json, struct, sys
import numpy as np

SEED, LVQ_EPOCHS, LVQ_LR = 1, 3, 0.1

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
    C, d = card["classes"], card["input"]["bytes"]

    proto = np.zeros((C, d), np.float32)
    for c in range(C):
        m = (y == c)
        proto[c] = X[m].mean(axis=0) if m.any() else 0

    rng = np.random.default_rng(SEED)
    n = X.shape[0]
    for _ in range(LVQ_EPOCHS):
        for i in rng.permutation(n):
            x = X[i].astype(np.float32)
            tc = int(y[i])
            dists = np.sum((proto - x) ** 2, axis=1)
            pc = int(np.argmin(dists))
            if pc == tc:
                proto[tc] += LVQ_LR * (x - proto[tc])
            else:
                proto[pc] -= LVQ_LR * (x - proto[pc])
                proto[tc] += LVQ_LR * (x - proto[tc])

    tables = np.zeros((C, d, 256), np.float32)
    for c in range(C):
        for j in range(d):
            w = proto[c, j]
            tables[c, j] = (np.arange(256, dtype=np.float32) - w) ** 2

    magic = 0x544F5250  # 'PROT'
    out = struct.pack("<3i", magic, d, C) + tables.astype("<f4").tobytes()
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
    if (nw < 12 || hd[0] != 0x544F5250) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 12 + 4L * C * d * 256) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *tables = (const float *)(hd + 3);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *dists = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float sum = 0.0f;
            for (int j = 0; j < d; j++)
                sum += tables[((long)c * d + j) * 256 + xi[j]];
            dists[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (dists[c] < dists[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```