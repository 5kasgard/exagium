```hypothesis
Family: label-qda (Quadratic Discriminant Analysis with per-class covariance matrices, regularized and features standardized).
Why: Optdigits pixels have class-dependent covariances; QDA captures this while remaining fast at inference (only 10*64^2 ops). Regularization and standardization ensure stability.
If it does not beat label-linear (0.9613) on dev, it shows that quadratic boundaries don't help or regularization is insufficient.
```

```python
"""label-qda: Quadratic Discriminant Analysis for fixed-size byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread, stdlib + numpy.
Features are standardized per feature (z-score) using training mean/std.
Per-class covariance regularized with lambda*I; lambda chosen on tuning split (last 20%).
Exports: magic, d, C, feature_mean[d], feature_std[d], then per class: prior, mean[d], inv_cov[d*d], log_det."""
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]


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

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X[:split], y[:split]
    X_val, y_val = X[split:], y[split:]

    # standardize on training portion
    f_mean = X_train.mean(axis=0).astype(np.float64)
    f_std = X_train.std(axis=0).astype(np.float64)
    f_std[f_std == 0] = 1.0
    Z_train = (X_train.astype(np.float64) - f_mean) / f_std
    Z_val = (X_val.astype(np.float64) - f_mean) / f_std

    best_lambda = LAMBDA_GRID[0]
    best_acc = -1.0

    for lam in LAMBDA_GRID:
        # compute class stats on Z_train
        priors = np.zeros(C, np.float64)
        means = np.zeros((C, d), np.float64)
        inv_covs = np.zeros((C, d, d), np.float64)
        log_dets = np.zeros(C, np.float64)
        for c in range(C):
            Xc = Z_train[y_train == c]
            n_c = len(Xc)
            priors[c] = n_c / len(Z_train)
            means[c] = Xc.mean(axis=0)
            cov = np.cov(Xc.T, ddof=0) + lam * np.eye(d)
            # ensure symmetric positive definite
            cov = (cov + cov.T) * 0.5
            inv_cov = np.linalg.inv(cov)
            sign, logdet = np.linalg.slogdet(cov)
            inv_covs[c] = inv_cov
            log_dets[c] = logdet

        # evaluate on validation
        correct = 0
        for i in range(len(Z_val)):
            x = Z_val[i]
            best_score = -np.inf
            best_c = 0
            for c in range(C):
                diff = x - means[c]
                quad = diff @ inv_covs[c] @ diff
                score = -0.5 * quad - 0.5 * log_dets[c] + math.log(priors[c])
                if score > best_score:
                    best_score = score
                    best_c = c
            if best_c == y_val[i]:
                correct += 1
        acc = correct / len(Z_val)
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    # retrain on all data with best_lambda
    f_mean_all = X.mean(axis=0).astype(np.float64)
    f_std_all = X.std(axis=0).astype(np.float64)
    f_std_all[f_std_all == 0] = 1.0
    Z_all = (X.astype(np.float64) - f_mean_all) / f_std_all

    priors = np.zeros(C, np.float64)
    means = np.zeros((C, d), np.float64)
    inv_covs = np.zeros((C, d, d), np.float64)
    log_dets = np.zeros(C, np.float64)
    for c in range(C):
        Xc = Z_all[y == c]
        n_c = len(Xc)
        priors[c] = n_c / n
        means[c] = Xc.mean(axis=0)
        cov = np.cov(Xc.T, ddof=0) + best_lambda * np.eye(d)
        cov = (cov + cov.T) * 0.5
        inv_cov = np.linalg.inv(cov)
        sign, logdet = np.linalg.slogdet(cov)
        inv_covs[c] = inv_cov
        log_dets[c] = logdet

    # write weights.bin
    # magic: 0x51444131 ("QDA1" little-endian)
    magic = 0x51444131
    header = struct.pack("<4i", magic, d, C, 0)
    # feature stats
    feat_bytes = np.concatenate([f_mean_all.astype(np.float32), f_std_all.astype(np.float32)]).tobytes()
    # per class
    class_bytes = bytearray()
    for c in range(C):
        class_bytes += struct.pack("<f", priors[c])
        class_bytes += means[c].astype(np.float32).tobytes()
        class_bytes += inv_covs[c].astype(np.float32).tobytes()
        class_bytes += struct.pack("<f", log_dets[c])

    out = header + feat_bytes + class_bytes
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-qda inference: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins). */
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
    if (nw < 16 || hd[0] != 0x51444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad dimensions\n"); return 3; }

    // expected size: header(16) + feat(2*d*4) + C*(4 + d*4 + d*d*4 + 4)
    long expected = 16 + 8L * d + (long)C * (4L + 4L * d + 4L * d * d + 4L);
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    const float *feat = (const float *)(hd + 4);
    const float *f_mean = feat;
    const float *f_std = feat + d;
    const float *class_data = feat + 2 * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *diff = malloc(sizeof(float) * d);
    float *temp = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        // standardize
        for (int j = 0; j < d; j++) {
            z[j] = (xi[j] - f_mean[j]) / f_std[j];
        }

        float best_score = -INFINITY;
        unsigned char best_c = 0;
        const float *ptr = class_data;
        for (int c = 0; c < C; c++) {
            float prior = *ptr++; ptr++; // prior
            const float *mean = ptr; ptr += d;
            const float *inv_cov = ptr; ptr += (long)d * d;
            float log_det = *ptr++; ptr++;

            // diff = z - mean
            for (int j = 0; j < d; j++) diff[j] = z[j] - mean[j];

            // temp = inv_cov @ diff
            for (int r = 0; r < d; r++) {
                float sum = 0.0f;
                for (int col = 0; col < d; col++) {
                    sum += inv_cov[(long)r * d + col] * diff[col];
                }
                temp[r] = sum;
            }

            // quad = diff @ temp
            float quad = 0.0f;
            for (int j = 0; j < d; j++) quad += diff[j] * temp[j];

            float score = -0.5f * quad - 0.5f * log_det + logf(prior);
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