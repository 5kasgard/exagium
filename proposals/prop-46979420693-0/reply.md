```hypothesis
Family: label-qda (Regularized Quadratic Discriminant Analysis).
Why: optdigits pixels exhibit class-dependent covariance structures; QDA captures this with per-class Gaussians, while regularization prevents overfitting on 2867 samples. The tuning split selects the ridge parameter.
Failure signal: dev accuracy ≤ 0.9613 (label-linear baseline).
```

```python
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0]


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

    # Split for hyperparameter tuning: first 80% train, last 20% validation (file order)
    split = int(0.8 * n)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    best_lambda = None
    best_acc = -1.0

    for lam in LAMBDA_GRID:
        means = np.zeros((C, d), dtype=np.float64)
        covs = np.zeros((C, d, d), dtype=np.float64)
        for c in range(C):
            Xc = X_train[y_train == c].astype(np.float64)
            if len(Xc) == 0:
                means[c] = X_train.mean(axis=0)
                covs[c] = np.eye(d) * lam
            else:
                means[c] = Xc.mean(axis=0)
                diff = Xc - means[c]
                cov = diff.T @ diff / len(Xc)
                cov += lam * np.eye(d)
                covs[c] = cov

        inv_covs = np.zeros_like(covs)
        logdets = np.zeros(C)
        for c in range(C):
            L = np.linalg.cholesky(covs[c])
            inv_covs[c] = np.linalg.inv(covs[c])
            logdets[c] = 2.0 * np.sum(np.log(np.diag(L)))

        correct = 0
        for i in range(len(X_val)):
            x = X_val[i].astype(np.float64)
            best_score = -np.inf
            best_c = 0
            for c in range(C):
                diff = x - means[c]
                score = -0.5 * (diff @ inv_covs[c] @ diff) - 0.5 * logdets[c]
                if score > best_score:
                    best_score = score
                    best_c = c
            if best_c == y_val[i]:
                correct += 1
        acc = correct / len(X_val)
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    # Retrain on full data with best_lambda
    means = np.zeros((C, d), dtype=np.float64)
    covs = np.zeros((C, d, d), dtype=np.float64)
    for c in range(C):
        Xc = X[y == c].astype(np.float64)
        means[c] = Xc.mean(axis=0)
        diff = Xc - means[c]
        cov = diff.T @ diff / len(Xc)
        cov += best_lambda * np.eye(d)
        covs[c] = cov

    inv_covs = np.zeros_like(covs)
    logdets = np.zeros(C)
    for c in range(C):
        L = np.linalg.cholesky(covs[c])
        inv_covs[c] = np.linalg.inv(covs[c])
        logdets[c] = 2.0 * np.sum(np.log(np.diag(L)))

    # Write weights: magic, d, C, reserved; then per class: mean[d], inv_cov[d*d], logdet[1] (all float32 LE)
    out = struct.pack("<4i", 0x51444152, d, C, 0)
    for c in range(C):
        out += means[c].astype("<f4").tobytes()
        out += inv_covs[c].astype("<f4").tobytes()
        out += np.array([logdets[c]], dtype="<f4").tobytes()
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
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t *hd = (uint32_t *)wbuf;
    if (hd[0] != 0x51444152) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = (int)hd[1];
    int C = (int)hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + (long)C * ((long)d + (long)d * d + 1) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *ptr = (const float *)(wbuf + 16);
    float *means = malloc((size_t)C * d * sizeof(float));
    float *inv_covs = malloc((size_t)C * d * d * sizeof(float));
    float *logdets = malloc((size_t)C * sizeof(float));
    for (int c = 0; c < C; c++) {
        memcpy(means + (size_t)c * d, ptr, (size_t)d * sizeof(float)); ptr += d;
        memcpy(inv_covs + (size_t)c * d * d, ptr, (size_t)d * d * sizeof(float)); ptr += d * d;
        logdets[c] = *ptr; ptr++;
    }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xd = malloc((size_t)d * sizeof(double));
    double *diff = malloc((size_t)d * sizeof(double));
    double *temp = malloc((size_t)d * sizeof(double));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xd[j] = (double)xi[j];

        double best_score = -1e300;
        unsigned char best_c = 0;
        for (int c = 0; c < C; c++) {
            const float *mean = means + (size_t)c * d;
            const float *inv_cov = inv_covs + (size_t)c * d * d;
            for (int j = 0; j < d; j++) diff[j] = xd[j] - (double)mean[j];
            for (int row = 0; row < d; row++) {
                double sum = 0.0;
                for (int col = 0; col < d; col++) {
                    sum += (double)inv_cov[row * d + col] * diff[col];
                }
                temp[row] = sum;
            }
            double quad = 0.0;
            for (int row = 0; row < d; row++) quad += diff[row] * temp[row];
            double score = -0.5 * quad - 0.5 * (double)logdets[c];
            if (score > best_score) {
                best_score = score;
                best_c = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_c, 1);
    }
    return 0;
}
```