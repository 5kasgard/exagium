```hypothesis
Shrinkage LDA (Linear Discriminant Analysis with diagonal shrinkage) models the per-class mean and shared covariance of the 64 pixel-count features, capturing correlations from pen-stroke structure that logistic regression ignores. Inference is 10 dot-products of length 64 (≈640 FMA), comparable to label-linear's cost. If dev accuracy does not exceed 0.9613, the Gaussian/shared-covariance assumption is too restrictive for these ordinal 0..16 pixels.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
SHRINK_GRID = [0.0, 0.01, 0.05, 0.1, 0.2, 0.5, 0.8, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    d, C = X_bytes.shape[1], card["classes"]
    n = len(y)

    # Deterministic split: last 20% in file order for tuning
    split = int(0.8 * n)
    X_tr, y_tr = X_bytes[:split].astype(np.float32), y[:split]
    X_tu, y_tu = X_bytes[split:].astype(np.float32), y[split:]

    # Class stats on training-proper
    rng = np.random.default_rng(SEED)
    priors = np.bincount(y_tr, minlength=C).astype(np.float32) / len(y_tr)
    means = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y_tr == c)
        if mask.any():
            means[c] = X_tr[mask].mean(axis=0)

    # Pooled covariance on training-proper
    S = np.zeros((d, d), np.float64)
    for c in range(C):
        mask = (y_tr == c)
        if mask.sum() > 1:
            Xc = X_tr[mask] - means[c]
            S += Xc.T @ Xc
    S /= (len(y_tr) - C)
    S_diag = np.diag(S).copy()

    best_lambda, best_acc = 0.0, -1.0
    for lam in SHRINK_GRID:
        Sigma = (1 - lam) * S + lam * np.diag(S_diag)
        # Ridge for invertibility
        Sigma += 1e-6 * np.trace(Sigma) / d * np.eye(d)
        try:
            Sigma_inv = np.linalg.inv(Sigma.astype(np.float32))
        except np.linalg.LinAlgError:
            continue
        W = (Sigma_inv @ means.T).T.astype(np.float32)          # C x d
        b = (-0.5 * np.sum(means * (means @ Sigma_inv.T), axis=1) + np.log(priors + 1e-12)).astype(np.float32)

        # Evaluate on tuning
        scores = X_tu @ W.T + b
        pred = scores.argmax(axis=1)
        acc = (pred == y_tu).mean()
        if acc > best_acc:
            best_acc, best_lambda = acc, lam

    # Retrain on full data with best_lambda
    X_all = X_bytes.astype(np.float32)
    priors = np.bincount(y, minlength=C).astype(np.float32) / n
    means = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            means[c] = X_all[mask].mean(axis=0)
    S = np.zeros((d, d), np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.sum() > 1:
            Xc = X_all[mask] - means[c]
            S += Xc.T @ Xc
    S /= (n - C)
    S_diag = np.diag(S).copy()
    Sigma = (1 - best_lambda) * S + best_lambda * np.diag(S_diag)
    Sigma += 1e-6 * np.trace(Sigma) / d * np.eye(d)
    Sigma_inv = np.linalg.inv(Sigma.astype(np.float32))
    W = (Sigma_inv @ means.T).T.astype(np.float32)              # C x d
    b = (-0.5 * np.sum(means * (means @ Sigma_inv.T), axis=1) + np.log(priors + 1e-12)).astype(np.float32)

    # Write weights: magic, d, C, W[C][d], b[C] (all float32 little-endian)
    magic = 0x4C444131  # "LDA1"
    out = struct.pack("<3i", magic, d, C)
    out += W.astype("<f4").tobytes()
    out += b.astype("<f4").tobytes()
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
    if (C < 1 || C > 256 || d != 64 || nw != 12 + 4L * ((long)C * d + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            for (int c = 0; c < C; c++) scores[c] += xj * W[(long)c * d + j];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```