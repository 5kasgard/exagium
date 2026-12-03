```hypothesis
Family: label-lda (Linear Discriminant Analysis). LDA models each class as a Gaussian with a shared covariance matrix, yielding a linear decision boundary. It is well-suited for optdigits because the 64 pixel counts are roughly Gaussian and classes differ mainly in mean. Training is deterministic (no random seed), O(d^3) for d=64, and inference requires only 64*10=640 multiply-adds per item – smaller and faster than label-linear's lookup tables. If dev accuracy does not exceed label-linear's 0.9613, the hypothesis fails.
```
```python
import json, struct, sys

import numpy as np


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
    X_bytes = b"".join(records(sys.argv[2]))
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n, d = X.shape
    C = card["classes"]

    # Standardize per feature
    mean = X.mean(axis=0).astype(np.float64)
    std = X.std(axis=0).astype(np.float64)
    std[std == 0] = 1.0
    Xs = (X - mean) / std

    # Class means and priors
    mu = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        priors[c] = mask.sum()
        mu[c] = Xs[mask].mean(axis=0)
    priors /= n

    # Pooled covariance
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        diff = Xs[y == c] - mu[c]
        Sigma += diff.T @ diff
    Sigma /= (n - C)

    # Regularize and invert
    Sigma += 1e-4 * np.eye(d)
    Sigma_inv = np.linalg.inv(Sigma)

    # Weights and bias for standardized features
    W_std = Sigma_inv @ mu.T                 # (d, C)
    b_std = -0.5 * np.diag(mu @ Sigma_inv @ mu.T) + np.log(priors)

    # Convert to raw features: x_raw = x_std * std + mean
    # score = x_std @ W_std + b_std = x_raw @ (W_std / std) + (b_std - mean @ (W_std / std))
    W_raw = (W_std / std).astype(np.float32)          # (d, C)
    b_raw = (b_std - mean @ (W_std / std)).astype(np.float32)  # (C,)

    # Write weights.bin: magic, d, C, then W_raw (d*C floats), then b_raw (C floats)
    magic = 0x4C444131  # "LDA1"
    out = struct.pack("<3i", magic, d, C)
    out += W_raw.ravel().tobytes()   # row-major: d rows, C columns
    out += b_raw.tobytes()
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
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 12 + 4L * ((long)d * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xv = xi[j];
            const float *w = W + (long)j * C;
            for (int c = 0; c < C; c++) sc[c] += xv * w[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```