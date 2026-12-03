```hypothesis
Family: label-lda (Linear Discriminant Analysis with per-pixel z-scoring).
Why: Optdigits pixels are roughly Gaussian per class with shared covariance; LDA's generative
estimate of the linear discriminant often beats discriminative logistic regression (label-linear)
on this classic task. Inference is identical cost to label-linear (precomputed per-byte tables,
single dot-product + bias), but training is closed-form, deterministic, and iteration-free.
Failure signal: dev accuracy ≤ 0.9613 (label-linear's score) means the Gaussian assumption
adds no value here.
```
```python
"""label-lda: Linear Discriminant Analysis for fixed-size byte items (ordinal only here).
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib+numpy. Exports per-byte lookup tables:
magic 0x4C444131, d, C, reserved; float32 T[d][256][C], b[C]."""
import json, struct, sys

import numpy as np

SEED = 1
REG = 1e-4  # covariance regularization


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
    d = X.shape[1]
    C = card["classes"]

    # Per-pixel z-scoring (ordinal only per card)
    mu = X.mean(axis=0).astype(np.float64)
    sd = X.std(axis=0).astype(np.float64)
    sd[sd == 0] = 1.0
    Z = (X.astype(np.float64) - mu) / sd  # n x d

    # Class stats
    priors = np.bincount(y, minlength=C).astype(np.float64)
    priors /= priors.sum()
    means = np.zeros((C, d), np.float64)
    for c in range(C):
        means[c] = Z[y == c].mean(axis=0) if (y == c).any() else 0.0

    # Pooled within-class covariance
    Sw = np.zeros((d, d), np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.sum() > 1:
            Zc = Z[mask] - means[c]
            Sw += Zc.T @ Zc
    Sw /= max(1, len(y) - C)
    Sw += REG * np.eye(d)

    # Discriminant weights: W_raw = Sw^{-1} @ means.T  (d x C)
    W_raw = np.linalg.solve(Sw, means.T).astype(np.float32)  # d x C
    # Biases: -0.5 * mu_c^T Sw^{-1} mu_c + log prior
    quad = np.einsum('cd,cd->c', means, (np.linalg.solve(Sw, means.T)).T)
    b_raw = (-0.5 * quad + np.log(priors + 1e-12)).astype(np.float32)  # C

    # Convert to per-byte tables: T[j, v, c] = ((v - mu_j)/sd_j) * W_raw[j, c]
    T = np.zeros((d, 256, C), np.float32)
    for j in range(d):
        z_vals = (np.arange(256, dtype=np.float32) - mu[j]) / sd[j]  # 256
        T[j] = z_vals[:, None] * W_raw[j, None, :]  # 256 x C
    # Adjust bias: b[c] = b_raw[c] - sum_j (mu_j/sd_j) * W_raw[j, c]
    b = b_raw - (mu / sd).astype(np.float32) @ W_raw  # C

    # Pack: magic, d, C, reserved; T (d*256*C), b (C)
    out = struct.pack("<4i", 0x4C444131, d, C, 0)
    out += T.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-lda inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte (class index 0..C-1).
 * Weights format: int32 magic(0x4C444131), d, C, reserved; float32 T[d][256][C], b[C]. */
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
    if (nw < 16 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || nw != 16 + 4L * ((long)d * 256 * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *T = (const float *)(hd + 4);
    const float *b = T + (long)d * 256 * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *acc = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        memcpy(acc, b, C * sizeof(float));
        for (int j = 0; j < d; j++) {
            const float *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```