```hypothesis
Family: label-lda (Linear Discriminant Analysis with pooled covariance and ridge regularization).
Why: Optdigits pixels are ordinal 0..16 with similar dynamic range; LDA's shared-covariance Gaussian assumption fits this structure well and often matches logistic regression accuracy while using the same O(d·C) inference cost (640 mul-adds/item). The single regularization strength is chosen on the tuning split (last 20% of train) then refit on all data.
Failure signal: If dev accuracy ≤ 0.961 (label-linear), the class-conditional covariances differ enough to violate LDA's shared-covariance assumption, or raw pixel scaling hurts without per-feature standardization.
```
```python
import json, math, struct, sys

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
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_tune = n // 5
    X_tr, X_tune = X[:-n_tune], X[-n_tune:]
    y_tr, y_tune = y[:-n_tune], y[-n_tune:]
    n_tr = X_tr.shape[0]

    # Grid search on lambda
    lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0, 100.0, 1000.0]
    best_lambda, best_acc = 1.0, -1.0

    for lam in lambdas:
        # Class stats on training portion
        counts = np.bincount(y_tr, minlength=C).astype(np.float64)
        priors = counts / counts.sum()
        means = np.zeros((C, d), dtype=np.float64)
        for c in range(C):
            if counts[c] > 0:
                means[c] = X_tr[y_tr == c].mean(axis=0)

        # Pooled covariance
        Sigma = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            Xc = X_tr[y_tr == c]
            if len(Xc) > 1:
                diff = Xc - means[c]
                Sigma += diff.T @ diff
        Sigma /= max(1, n_tr - C)
        Sigma += lam * np.eye(d)

        try:
            Sigma_inv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            continue

        W = Sigma_inv @ means.T                 # (d, C)
        b = np.zeros(C, dtype=np.float64)
        for c in range(C):
            b[c] = -0.5 * means[c] @ W[:, c] + math.log(priors[c] + 1e-12)

        # Evaluate on tuning split
        scores = X_tune.astype(np.float64) @ W + b
        acc = (scores.argmax(axis=1) == y_tune).mean()
        if acc > best_acc:
            best_acc, best_lambda = acc, lam

    # Refit on all data with best lambda
    counts = np.bincount(y, minlength=C).astype(np.float64)
    priors = counts / counts.sum()
    means = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        if counts[c] > 0:
            means[c] = X[y == c].mean(axis=0)

    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        Xc = X[y == c]
        if len(Xc) > 1:
            diff = Xc - means[c]
            Sigma += diff.T @ diff
    Sigma /= max(1, n - C)
    Sigma += best_lambda * np.eye(d)

    Sigma_inv = np.linalg.inv(Sigma)
    W = Sigma_inv @ means.T
    b = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b[c] = -0.5 * means[c] @ W[:, c] + math.log(priors[c] + 1e-12)

    # Save: magic, d, C, W[d*C], b[C] (all little-endian)
    out = struct.pack("<3i", 0x4C444131, d, C)          # 'LDA1'
    out += W.astype(np.float32).tobytes()
    out += b.astype(np.float32).tobytes()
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
    if (C < 1 || C > 256 || nw != 12 + 4L * d * C + 4L * C) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)d * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xv = (float)xi[j];
            for (int c = 0; c < C; c++) scores[c] += xv * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```