```hypothesis
label-quad: multinomial logistic regression on an explicit degree-2 polynomial map
(phi = pixels/16 plus all pairwise products i <= j). L2 is selected on the tuning split
(last 20% of train.in in file order), then retrained on all of train. Optdigits is not
linearly separable (label-linear 0.9613) but degree-2 kernels typically reach ~0.985+,
so this should pass label-gbdt's 0.9791 dev accuracy. It fails if dev accuracy is not
clearly above 0.9791 (within one standard error).
```

```python
"""Quadratic logit family for fixed-size byte label tasks.
Feature map phi(x) = [x/16; (x/16)_i*(x/16)_j for i<=j], multinomial logistic
regression with Adam. L2 is chosen on the tuning split (last 20% of train.in in file
order), then the model is retrained on all of train.
Weights: int32 magic 0x51414432, d, C, D; float32 W[D*C] row-major, b[C]."""
import json
import math
import os
import struct
import sys

import numpy as np

os.environ.setdefault("OMP_NUM_THREADS", "1")
os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")

MAGIC = 0x51414432
LR = 3e-3
BATCH = 64
MAX_EPOCHS = 100
L2_GRID = [1e-7, 1e-6, 1e-5, 1e-4, 1e-3, 1e-2]


def records(path):
    data = open(path, "rb").read()
    out = []
    i = 0
    while i < len(data):
        (k,) = struct.unpack_from("<I", data, i)
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_phi(Xf):
    n, d = Xf.shape
    D = d + d * (d + 1) // 2
    Z = np.empty((n, D), dtype=np.float64)
    Z[:, :d] = Xf
    idx = d
    for i in range(d):
        xi = Xf[:, i]
        for j in range(i, d):
            Z[:, idx] = xi * Xf[:, j]
            idx += 1
    return Z


def fit(Z, y, n, D, C, l2):
    W = np.zeros((D, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    mW = np.zeros_like(W)
    vW = np.zeros_like(W)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    t = 0
    for _ in range(MAX_EPOCHS):
        for s in range(0, n, BATCH):
            z = Z[s:s + BATCH]
            yy = y[s:s + BATCH]
            m = z.shape[0]
            sc = z @ W + b
            sc -= sc.max(axis=1, keepdims=True)
            np.exp(sc, out=sc)
            sc /= sc.sum(axis=1, keepdims=True)
            sc[np.arange(m), yy] -= 1.0
            G = sc / m
            gW = z.T @ G + l2 * W
            gb = G.sum(axis=0)
            t += 1
            mW *= 0.9
            mW += 0.1 * gW
            vW *= 0.999
            vW += 0.001 * gW * gW
            W -= LR * (mW / (1.0 - 0.9 ** t)) / (np.sqrt(vW / (1.0 - 0.999 ** t)) + 1e-8)
            mb *= 0.9
            mb += 0.1 * gb
            vb *= 0.999
            vb += 0.001 * gb * gb
            b -= LR * (mb / (1.0 - 0.9 ** t)) / (np.sqrt(vb / (1.0 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d = int(card["input"]["bytes"])
    C = int(card["classes"])
    n = X.shape[0]
    Xf = X.astype(np.float64) / 16.0
    Z = build_phi(Xf)
    D = Z.shape[1]
    n_val = max(1, math.ceil(0.2 * n))
    n_tr = n - n_val
    best_l2 = L2_GRID[0]
    best_acc = -1.0
    for l2 in L2_GRID:
        W, b = fit(Z[:n_tr], y[:n_tr], n_tr, D, C, l2)
        sc = Z[n_tr:] @ W + b
        acc = float((sc.argmax(axis=1) == y[n_tr:]).mean())
        if acc > best_acc:
            best_acc = acc
            best_l2 = l2
    W, b = fit(Z, y, n, D, C, best_l2)
    out = struct.pack("<4i", MAGIC, d, C, D)
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Quadratic logit: ./infer weights.bin in.rec N
 * phi = [x/16, (x/16)_i*(x/16)_j for i<=j]; multinomial logit, first max wins.
 * Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END);
    long sz = ftell(f);
    fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(sz ? sz : 1);
    if (fread(b, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    *n = sz;
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    if (N < 0) N = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x51414432) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2], D = hd[3];
    if (d < 1 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    long Dcheck = (long)d + (long)d * ((long)d + 1) / 2;
    if (D != Dcheck) { fprintf(stderr, "bad weights\n"); return 3; }
    long expect = 16 + 4L * ((long)D * C + C);
    if (nw != expect) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(hd + 4);
    const float *b = W + (long)D * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    float *xf = malloc(sizeof(float) * (size_t)d);
    float *s = malloc(sizeof(float) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xf[j] = xi[j] * (1.0f / 16.0f);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < d; j++) {
            const float *w = W + (long)j * C;
            float v = xf[j];
            for (int c = 0; c < C; c++) s[c] += v * w[c];
        }
        long p = d;
        for (int j = 0; j < d; j++) {
            float vj = xf[j];
            for (int jj = j; jj < d; jj++) {
                float v = vj * xf[jj];
                const float *w = W + p * C;
                p++;
                for (int c = 0; c < C; c++) s[c] += v * w[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    free(xf);
    free(s);
    free(x);
    free(hd);
    return 0;
}
```