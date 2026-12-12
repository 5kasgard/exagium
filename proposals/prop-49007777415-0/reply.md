```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage).
Why: Optdigits features are 64 ordinal pixel counts (0–16) with similar scales; LDA's shared-covariance
quadratic form reduces to a linear classifier after whitening, which often matches or beats logistic
regression on small, Gaussian-like data. Shrinkage (Ledoit-Wolf style) stabilizes the covariance
estimate with only 2867 training samples. Inference is a single matrix-vector multiply per item
(like label-linear) but with a whitened feature space, so cost stays ~5k Ir/item.
Failure signal: dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```

```python
"""label-lda: Linear Discriminant Analysis with shrinkage regularization.
train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single-thread, stdlib + numpy.
Exports: magic 0x4C444131, d, C, alpha, mean[d], std[d], W[C][d], b[C] (all float32 little-endian)."""
import json, math, struct, sys

import numpy as np

SEED = 1
ALPHA_GRID = [0.0, 0.01, 0.1, 0.3, 0.5, 0.7, 0.9, 1.0]  # shrinkage intensity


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
    n = X.shape[0]

    # Global standardization (helps numerical stability)
    rng = np.random.default_rng(SEED)
    mean = X.mean(axis=0, dtype=np.float64)
    std = X.std(axis=0, dtype=np.float64)
    std[std == 0] = 1.0
    Xs = (X - mean) / std  # float64

    # Tuning split: last 20% in file order
    split = int(0.8 * n)
    Xtr, Xva = Xs[:split], Xs[split:]
    ytr, yva = y[:split], y[split:]

    # Pooled within-class covariance on training split
    classes = np.arange(C)
    prior = np.bincount(ytr, minlength=C) / len(ytr)
    mu = np.zeros((C, d), dtype=np.float64)
    for c in classes:
        mu[c] = Xtr[ytr == c].mean(axis=0) if np.any(ytr == c) else 0.0
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        Xc = Xtr[ytr == c]
        if len(Xc) > 1:
            Sw += (Xc - mu[c]).T @ (Xc - mu[c])
    Sw /= max(1, len(ytr) - C)

    # Shrinkage target: scaled identity
    tr = np.trace(Sw) / d
    best_alpha, best_acc = 0.0, -1.0
    for alpha in ALPHA_GRID:
        S_reg = (1 - alpha) * Sw + alpha * tr * np.eye(d)
        # Solve S_reg @ W^T = mu^T  => W = mu @ inv(S_reg)
        try:
            W = mu @ np.linalg.inv(S_reg)
        except np.linalg.LinAlgError:
            continue
        b = -0.5 * np.sum(mu * W, axis=1) + np.log(prior + 1e-12)
        scores = Xva @ W.T + b
        pred = scores.argmax(axis=1)
        acc = (pred == yva).mean()
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # Retrain on full data with best_alpha
    prior_full = np.bincount(y, minlength=C) / n
    mu_full = np.zeros((C, d), dtype=np.float64)
    for c in classes:
        mu_full[c] = Xs[y == c].mean(axis=0) if np.any(y == c) else 0.0
    Sw_full = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        Xc = Xs[y == c]
        if len(Xc) > 1:
            Sw_full += (Xc - mu_full[c]).T @ (Xc - mu_full[c])
    Sw_full /= max(1, n - C)
    tr_full = np.trace(Sw_full) / d
    S_reg = (1 - best_alpha) * Sw_full + best_alpha * tr_full * np.eye(d)
    W = mu_full @ np.linalg.inv(S_reg)
    b = -0.5 * np.sum(mu_full * W, axis=1) + np.log(prior_full + 1e-12)

    # Pack weights: magic, d, C, alpha, mean[d], std[d], W[C*d], b[C]
    out = struct.pack("<4i f", 0x4C444131, d, C, 0, np.float32(best_alpha))
    out += np.array(mean, dtype=np.float32).tobytes()
    out += np.array(std, dtype=np.float32).tobytes()
    out += np.array(W, dtype=np.float32).tobytes()
    out += np.array(b, dtype=np.float32).tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-lda inference: ./infer weights.bin in.rec N
 * Input record: d bytes (uint8). Output record: 1 byte class index.
 * Weights format: magic(0x4C444131), d, C, _pad, alpha, mean[d], std[d], W[C][d], b[C] (all float32 LE). */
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hdr = (uint32_t *)wb;
    if (hdr[0] != 0x4C444131) { fprintf(stderr, "bad magic\n"); return 3; }
    int d = (int)hdr[1], C = (int)hdr[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad dims\n"); return 3; }
    float alpha = *(float *)(hdr + 4);
    const float *mean = (const float *)(hdr + 5);
    const float *std = mean + d;
    const float *W = std + d;
    const float *b = W + (size_t)C * d;
    size_t expected = 20 + (size_t)(2 * d + C * d + C) * 4;
    if (nw != (long)expected) { fprintf(stderr, "bad weights size %ld != %zu\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *xstd = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xstd[j] = (xi[j] - mean[j]) / std[j];
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *wc = W + (size_t)c * d;
            for (int j = 0; j < d; j++) sum += xstd[j] * wc[j];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```