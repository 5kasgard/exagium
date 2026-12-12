```hypothesis
Family: label-lda (Regularized Linear Discriminant Analysis).  
Why: optdigits pixels have strong spatial correlations; label-linear z-scores each pixel independently then learns a linear map, ignoring covariances. LDA uses the pooled covariance (ridge-regularized) to rotate/scale the normalized features, yielding the Bayes-optimal linear classifier under Gaussian shared-covariance assumption. It adds no inference cost over label-linear (same table format, H=0) and trains in milliseconds via a single 64×64 solve.  
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or numerical instability in covariance inversion.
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
    C = card["classes"]
    d = X.shape[1]

    # Per-feature z-scoring (all features are ordinal per card)
    mu = X.mean(axis=0).astype(np.float64)
    sigma = X.std(axis=0).astype(np.float64)
    sigma[sigma == 0] = 1.0
    Xn = (X - mu) / sigma  # n x d

    # Class means and priors
    class_means = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        priors[c] = mask.mean()
        if mask.any():
            class_means[c] = Xn[mask].mean(axis=0)

    # Pooled within-class covariance
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        nc = mask.sum()
        if nc > 1:
            diff = Xn[mask] - class_means[c]
            Sigma += diff.T @ diff
    Sigma /= (X.shape[0] - C)

    # Ridge regularization (data-dependent, no tuning needed)
    alpha = 1e-3 * np.trace(Sigma) / d
    Sigma_reg = Sigma + alpha * np.eye(d)

    # LDA weights: W = Sigma^{-1} M^T  (d x C)
    W = np.linalg.solve(Sigma_reg, class_means.T).astype(np.float32)

    # LDA biases: -0.5 * diag(M Sigma^{-1} M^T) + log prior
    quad = np.sum(class_means * W.T, axis=1)  # C
    bias = (-0.5 * quad + np.log(priors + 1e-12)).astype(np.float32)

    # Build per-byte lookup tables T[j][v][c] = ((v - mu_j)/sigma_j) * W[j,c]
    T = np.empty((d, 256, C), dtype=np.float32)
    for j in range(d):
        norm_vals = (np.arange(256, dtype=np.float32) - mu[j]) / sigma[j]
        T[j, :, :] = norm_vals[:, None] * W[j, :]

    # Export in label-linear table format (H=0)
    magic, H = 0x54424C31, 0
    out = struct.pack("<4i", magic, d, H, C)
    out += T.astype("<f4").tobytes()
    out += bias.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Table family (linear) for label tasks: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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

/* next record of a record file: 4-byte little-endian length, then the bytes. */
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
    int d = hd[1], H = hd[2], C = hd[3], W = H ? H : C;
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * W + W + (H ? (long)H * C + C : 0))) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4), *b1 = T + (long)d * 256 * W, *W2 = b1 + W, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * W), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int w = 0; w < W; w++) acc[w] = b1[w];
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * W;
            for (int w = 0; w < W; w++) acc[w] += t[w];
        }
        const float *sc = acc;
        if (H) {
            for (int c = 0; c < C; c++) s[c] = b2[c];
            for (int u = 0; u < H; u++) {
                float h = acc[u] > 0.0f ? acc[u] : 0.0f;
                for (int c = 0; c < C; c++) s[c] += h * W2[(long)u * C + c];
            }
            sc = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```