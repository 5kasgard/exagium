```hypothesis
Family: label-lda (Linear Discriminant Analysis with fixed 0.1 shrinkage).
Why: Optdigits pixels are approximately Gaussian per class; LDA's shared covariance is a strong inductive bias that often beats logistic regression on small-digit data. Shrinkage stabilizes the 64×64 covariance with ~2867 samples. Inference is a single matrix-vector multiply per class (640 FLOPs), no large lookup tables, so CPU cost should be lower than label-linear.
Failure: If dev accuracy ≤ 0.9613 (label-linear) or inference cost ≥ 5058 Ir/item.
```
```python
import json, struct, sys
import numpy as np

SHRINKAGE = 0.1

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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

    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Z = (X - mean) / std

    priors = np.bincount(y, minlength=C).astype(np.float64) / n
    mu = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mu[c] = Z[y == c].mean(axis=0)

    S = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Zc = Z[y == c] - mu[c]
        S += Zc.T @ Zc
    S /= (n - C)

    trace_S = np.trace(S)
    target = (trace_S / d) * np.eye(d, dtype=np.float64)
    S_shrunk = (1.0 - SHRINKAGE) * S + SHRINKAGE * target

    P = np.linalg.inv(S_shrunk).astype(np.float32)
    P_mu = (P @ mu.T).T.astype(np.float32)
    const = np.zeros(C, dtype=np.float32)
    for c in range(C):
        const[c] = -0.5 * mu[c] @ P_mu[c] + np.log(priors[c])

    out = struct.pack("<3i", 0x4C444131, d, C)
    out += mean.astype("<f4").tobytes()
    out += std.astype("<f4").tobytes()
    out += P_mu.astype("<f4").tobytes()
    out += const.astype("<f4").tobytes()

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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12 + 4L * (2L * d + (long)C * (d + 1));
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    float *mean = (float *)(hd + 3);
    float *std = mean + d;
    float *P_mu = std + d;
    float *cst = P_mu + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - mean[j]) / std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = cst[c];
            const float *pm = P_mu + (long)c * d;
            for (int j = 0; j < d; j++) {
                sum += z[j] * pm[j];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```