```hypothesis
Family: label-lda (Linear Discriminant Analysis). A generative linear classifier modeling each class as a Gaussian with shared covariance, regularized and solved in closed form. On optdigits the 64 pixel-count features are roughly continuous and similarly scaled; LDA's inverse-covariance weighting often matches or slightly beats logistic regression (label-linear) while using a tiny weights file (~2.6 KiB vs ~655 KiB) and fewer memory accesses per item. If dev accuracy ≤ 0.9613 the Gaussian assumption is too crude for these discrete counts.
```

```python
"""label-lda: Linear Discriminant Analysis with shared covariance.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic, single-threaded, stdlib+numpy only."""
import json, struct, sys

import numpy as np

REG = 1e-3  # covariance regularization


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
    n = X.shape[0]

    Xf = X.astype(np.float64)

    priors = np.zeros(C, dtype=np.float64)
    means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        nc = mask.sum()
        priors[c] = nc / n
        means[c] = Xf[mask].mean(axis=0)

    cov = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        Xc = Xf[mask] - means[c]
        cov += Xc.T @ Xc
    cov /= (n - C)

    cov.flat[::d + 1] += REG
    inv_cov = np.linalg.inv(cov)

    W = np.zeros((C, d), dtype=np.float32)
    b = np.zeros(C, dtype=np.float32)
    for c in range(C):
        W[c] = (inv_cov @ means[c]).astype(np.float32)
        b[c] = (-0.5 * means[c] @ inv_cov @ means[c] + np.log(priors[c])).astype(np.float32)

    magic = 0x4C444131  # 'LDA1'
    out = struct.pack("<3i", magic, d, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lda inference: ./infer weights.bin in.rec N
 * Weights format: int32 magic(0x4C444131), d, C; float32 W[C][d], b[C] (row-major).
 * Each input record is d bytes; output is one byte argmax_c (x·W_c + b_c). */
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
    if (C < 1 || C > 256 || nw != 12 + 4L * ((long)C * d + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = W + (long)c * d;
            for (int j = 0; j < d; j++) sum += xi[j] * wc[j];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```