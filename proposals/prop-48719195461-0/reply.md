```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage).
Why: Optdigits is a classic LDA benchmark; the Gaussian generative assumption fits pixel-count features well. LDA yields a linear decision boundary (same inference cost as label-linear) but often higher accuracy on small/medium datasets because it models class covariances. Shrinkage (lambda=0.1) stabilizes the shared covariance estimate. Deterministic, no iterative hyperparameters.
Failure signal: If dev accuracy <= 0.9613 (label-linear), the Gaussian assumption is too crude or shrinkage harms discrimination.
```
```python
"""label-lda: Linear Discriminant Analysis with shrinkage for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Exports weights in TBL1 format (same as label-linear): magic 0x54424C31, d, H=0, C;
float32 T[d][256][C], b1[C]. Inference is a linear lookup-table sum."""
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
    n = X.shape[0]

    # Z-score each ordinal feature (all features are ordinal per card)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float64) - mu) / sd

    # Class priors and means in z-space
    priors = np.bincount(y, minlength=C).astype(np.float64) / n
    M = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        M[c] = Z[y == c].mean(axis=0) if np.any(y == c) else 0.0

    # Shared covariance with shrinkage (lambda = 0.1)
    lam = 0.1
    Sigma = np.cov(Z, rowvar=False, bias=True)  # d x d
    tr = np.trace(Sigma) / d
    Sigma = (1 - lam) * Sigma + lam * tr * np.eye(d)

    # Discriminant weights: W_lda = Sigma^{-1} M^T  (d x C)
    W_lda = np.linalg.solve(Sigma, M.T).astype(np.float64)  # d x C

    # Biases: -0.5 * M_c Sigma^{-1} M_c^T + log prior_c
    b_lda = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b_lda[c] = -0.5 * M[c] @ W_lda[:, c] + np.log(priors[c] + 1e-12)

    # Convert to raw-feature lookup tables T[j][v][c] = v * (W_lda[j,c] / sd[j])
    # and bias b1[c] = -sum_j mu[j] * W_lda[j,c] / sd[j] + b_lda[c]
    W_raw = W_lda / sd[:, None]  # d x C
    T = np.zeros((d, 256, C), dtype=np.float32)
    for j in range(d):
        T[j, :, :] = (np.arange(256, dtype=np.float32)[:, None] * W_raw[j].astype(np.float32))
    b1 = (-mu @ W_raw + b_lda).astype(np.float32)

    # Pack TBL1 format
    magic = 0x54424C31
    H = 0
    W = C
    header = struct.pack("<4i", magic, d, H, C)
    body = T.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(header + body)


if __name__ == "__main__":
    main()
```
```c
/* label-lda inference: ./infer weights.bin in.rec N
 * Linear model (H=0) in TBL1 format. Each input record is d bytes; output is one byte class (argmax). */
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
    if (nw < 16 || hd[0] != 0x54424C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], H = hd[2], C = hd[3];
    if (H != 0) { fprintf(stderr, "label-lda expects H=0\n"); return 3; }
    int W = C;
    long expected = 16L + 4L * ((long)d * 256 * W + W);
    if (C < 1 || C > 256 || nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *T = (const float *)(hd + 4);
    const float *b1 = T + (long)d * 256 * W;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *sc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) sc[c] = b1[c];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int c = 0; c < C; c++) sc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```