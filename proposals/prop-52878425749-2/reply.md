```hypothesis
Family: label-rqda (Regularized Quadratic Discriminant Analysis). Per-class Gaussian with ridge-regularized covariance (Σ_c + λI), fitted on z-scored 8×8 pixels. Captures pixel correlations better than LDA (shared cov) or diagonal NB; ridge stabilizes 64×64 covariances on 2.8k samples. Fast O(C·d²) inference via precomputed precision matrices. Tuning λ on last 20% of train. Failure: dev accuracy < 0.975 or train-dev gap > 0.03 indicating over/under-regularization.
```
```python
import json, math, struct, sys

import numpy as np

SEED = 1
LAMBDA_GRID = [1e-4, 3e-4, 1e-3, 3e-3, 1e-2, 3e-2, 1e-1, 3e-1, 1.0, 3.0, 10.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Tuning split: last 20% in file order
    n_tune = n // 5
    idx_all = np.arange(n)
    idx_tr = idx_all[:-n_tune]
    idx_va = idx_all[-n_tune:]

    # Feature standardization on full train (as in label-linear)
    mu = X.mean(axis=0, dtype=np.float64)
    sd = X.std(axis=0, dtype=np.float64)
    sd[sd == 0] = 1.0
    Z = (X - mu) / sd  # (n, d) float64

    best_lam = LAMBDA_GRID[0]
    best_acc = -1.0

    for lam in LAMBDA_GRID:
        # Per-class stats on training split
        means = np.zeros((C, d), dtype=np.float64)
        precs = np.zeros((C, d, d), dtype=np.float64)
        logdets = np.zeros(C, dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        for c in range(C):
            mask = (y[idx_tr] == c)
            n_c = mask.sum()
            if n_c == 0:
                # Fallback: uniform prior, zero mean, identity precision
                means[c] = 0.0
                precs[c] = np.eye(d) / lam
                logdets[c] = d * math.log(lam)
                priors[c] = 1.0 / C
                continue
            Zc = Z[idx_tr[mask]]
            mu_c = Zc.mean(axis=0)
            # Covariance with ridge
            diff = Zc - mu_c
            Sigma = (diff.T @ diff) / n_c + lam * np.eye(d)
            # Precision and log-det via Cholesky
            try:
                L = np.linalg.cholesky(Sigma)
                prec = np.linalg.inv(Sigma)
                logdet = 2.0 * np.sum(np.log(np.diag(L)))
            except np.linalg.LinAlgError:
                # Fallback
                prec = np.eye(d) / lam
                logdet = d * math.log(lam)
            means[c] = mu_c
            precs[c] = prec
            logdets[c] = logdet
            priors[c] = n_c / len(idx_tr)

        # Evaluate on validation split
        correct = 0
        for i in idx_va:
            z = Z[i]
            best_score = -np.inf
            best_c = 0
            for c in range(C):
                diff = z - means[c]
                # -0.5 * diff^T @ prec @ diff - 0.5 * logdet + log prior
                score = -0.5 * (diff @ precs[c] @ diff) - 0.5 * logdets[c] + math.log(priors[c] + 1e-12)
                if score > best_score:
                    best_score = score
                    best_c = c
            if best_c == y[i]:
                correct += 1
        acc = correct / len(idx_va)
        if acc > best_acc:
            best_acc = acc
            best_lam = lam

    # Retrain on full data with best_lam
    means = np.zeros((C, d), dtype=np.float64)
    precs = np.zeros((C, d, d), dtype=np.float64)
    logdets = np.zeros(C, dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        if n_c == 0:
            means[c] = 0.0
            precs[c] = np.eye(d) / best_lam
            logdets[c] = d * math.log(best_lam)
            priors[c] = 1.0 / C
            continue
        Zc = Z[mask]
        mu_c = Zc.mean(axis=0)
        diff = Zc - mu_c
        Sigma = (diff.T @ diff) / n_c + best_lam * np.eye(d)
        try:
            L = np.linalg.cholesky(Sigma)
            prec = np.linalg.inv(Sigma)
            logdet = 2.0 * np.sum(np.log(np.diag(L)))
        except np.linalg.LinAlgError:
            prec = np.eye(d) / best_lam
            logdet = d * math.log(best_lam)
        means[c] = mu_c
        precs[c] = prec
        logdets[c] = logdet
        priors[c] = n_c / n

    # Export weights: magic, d, C, best_lam, mu[d], sd[d], means[C][d], precs[C][d][d], logdets[C], log_priors[C]
    magic = 0x52514441  # 'RQDA'
    out = struct.pack("<4i", magic, d, C, 0)  # last int unused padding for alignment
    out += np.array([best_lam], dtype=np.float32).tobytes()
    out += mu.astype(np.float32).tobytes()
    out += sd.astype(np.float32).tobytes()
    out += means.astype(np.float32).tobytes()
    out += precs.astype(np.float32).tobytes()
    out += logdets.astype(np.float32).tobytes()
    out += np.log(priors + 1e-12).astype(np.float32).tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t *hd = (int32_t *)wb;
    if (nw < 16 || hd[0] != 0x52514441) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "bad dims %d %d\n", d, C); return 3; }
    float *p = (float *)(hd + 4);
    float lambda = p[0];
    float *mu = p + 1;
    float *sd = mu + d;
    float *means = sd + d;
    float *precs = means + (long)C * d;
    float *logdets = precs + (long)C * d * d;
    float *logpriors = logdets + C;
    long expected = 16 + 4L * (1 + d + d + (long)C * d + (long)C * d * d + C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *z = malloc(sizeof(float) * d);
    float *diff = malloc(sizeof(float) * d);
    float *tmp = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) z[j] = (xi[j] - mu[j]) / sd[j];

        float best_score = -INFINITY;
        int best_c = 0;
        for (int c = 0; c < C; c++) {
            float *mean_c = means + (long)c * d;
            float *prec_c = precs + (long)c * d * d;
            for (int j = 0; j < d; j++) diff[j] = z[j] - mean_c[j];
            // tmp = prec_c @ diff
            for (int r = 0; r < d; r++) {
                float sum = 0.0f;
                float *row = prec_c + (long)r * d;
                for (int col = 0; col < d; col++) sum += row[col] * diff[col];
                tmp[r] = sum;
            }
            float quad = 0.0f;
            for (int j = 0; j < d; j++) quad += diff[j] * tmp[j];
            float score = -0.5f * quad - 0.5f * logdets[c] + logpriors[c];
            if (score > best_score) { best_score = score; best_c = c; }
        }
        unsigned char out = (unsigned char)best_c;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```