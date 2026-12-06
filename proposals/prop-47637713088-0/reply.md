```hypothesis
Family: label-qda (Quadratic Discriminant Analysis with diagonal shrinkage).
Why: Optdigits pixels are ordinal (0..16) and correlated; QDA captures per-class covariance, giving quadratic boundaries that often beat linear models on this task. Shrinkage prevents overfitting on the modest training set.
Failure signal: Dev accuracy ≤ 0.9613 (label-linear) or inference cost > 2× label-linear.
```
```python
import json, math, struct, sys
import numpy as np

SEED = 1
SHRINKAGE_GRID = [0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def cholesky_lower(A):
    """Return lower-triangular L such that A = L L^T. A is (d,d) float64."""
    d = A.shape[0]
    L = np.zeros_like(A)
    for i in range(d):
        for j in range(i + 1):
            s = A[i, j]
            for k in range(j):
                s -= L[i, k] * L[j, k]
            if i == j:
                if s <= 0:
                    return None
                L[i, j] = math.sqrt(s)
            else:
                L[i, j] = s / L[j, j]
    return L


def log_likelihood(x, mean, L, log_prior, log_diag_sum):
    """x, mean: (d,) float64. L: lower-triangular (d,d) float64."""
    d = x.shape[0]
    z = np.zeros(d, dtype=np.float64)
    for i in range(d):
        s = x[i] - mean[i]
        for k in range(i):
            s -= L[i, k] * z[k]
        z[i] = s / L[i, i]
    quad = np.dot(z, z)
    return log_prior - 0.5 * quad - log_diag_sum


def evaluate(X, y, means, Ls, log_priors, log_diag_sums):
    correct = 0
    for xi, yi in zip(X, y):
        best_c, best_ll = -1, -1e300
        for c in range(len(means)):
            ll = log_likelihood(xi, means[c], Ls[c], log_priors[c], log_diag_sums[c])
            if ll > best_ll:
                best_ll, best_c = ll, c
        if best_c == yi:
            correct += 1
    return correct / len(y)


def main():
    card = json.load(open(sys.argv[1]))
    X_all = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"]).astype(np.float64)
    y_all = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = X_all.shape[1]
    n = X_all.shape[0]

    # split: last 20% for tuning
    split = int(0.8 * n)
    X_train, y_train = X_all[:split], y_all[:split]
    X_tune, y_tune = X_all[split:], y_all[split:]

    rng = np.random.default_rng(SEED)

    # Compute per-class statistics on full train (for final model) and on train split (for tuning)
    def compute_stats(X, y):
        means = np.zeros((C, d), dtype=np.float64)
        covs = np.zeros((C, d, d), dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        for c in range(C):
            mask = (y == c)
            Xc = X[mask]
            n_c = Xc.shape[0]
            priors[c] = n_c / X.shape[0]
            means[c] = Xc.mean(axis=0)
            # covariance with denominator n_c (MLE)
            diff = Xc - means[c]
            covs[c] = diff.T @ diff / n_c
        return means, covs, priors

    # Grid search on tuning split
    best_alpha, best_acc = 0.0, -1.0
    for alpha in SHRINKAGE_GRID:
        means_tr, covs_tr, priors_tr = compute_stats(X_train, y_train)
        Ls = []
        log_diag_sums = []
        valid = True
        for c in range(C):
            # shrink towards diagonal
            cov_shrunk = (1 - alpha) * covs_tr[c] + alpha * np.diag(np.diag(covs_tr[c]))
            L = cholesky_lower(cov_shrunk)
            if L is None:
                valid = False
                break
            Ls.append(L)
            log_diag_sums.append(np.log(np.diag(L)).sum())
        if not valid:
            continue
        log_priors = np.log(priors_tr)
        acc = evaluate(X_tune, y_tune, means_tr, Ls, log_priors, log_diag_sums)
        if acc > best_acc:
            best_acc, best_alpha = acc, alpha

    # Train final model on all data with best_alpha
    means, covs, priors = compute_stats(X_all, y_all)
    Ls_final = []
    log_diag_sums_final = []
    for c in range(C):
        cov_shrunk = (1 - best_alpha) * covs[c] + alpha * np.diag(np.diag(covs[c]))
        L = cholesky_lower(cov_shrunk)
        if L is None:
            # fallback: add tiny diagonal
            cov_shrunk += 1e-6 * np.eye(d)
            L = cholesky_lower(cov_shrunk)
        Ls_final.append(L)
        log_diag_sums_final.append(np.log(np.diag(L)).sum())

    # Pack weights: magic, d, C, best_alpha; then per class: log_prior, mean[d], L[lower_tri]
    magic = 0x51444131  # 'QDA1'
    lower_tri_size = d * (d + 1) // 2
    out = struct.pack("<4if", magic, d, C, 0, best_alpha)  # 0 reserved
    for c in range(C):
        out += struct.pack("<f", np.log(priors[c]).astype(np.float32))
        out += means[c].astype(np.float32).tobytes()
        L = Ls_final[c]
        # lower triangular row-major
        for i in range(d):
            for j in range(i + 1):
                out += struct.pack("<f", np.float32(L[i, j]))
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
    if (nw < 20) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | wb[3] << 24;
    if (magic != 0x51444131) { fprintf(stderr, "bad magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t C = *(int32_t*)(wb + 8);
    /* reserved = *(int32_t*)(wb + 12); */
    float alpha = *(float*)(wb + 16);
    (void)alpha;

    size_t lower_tri = (size_t)d * (d + 1) / 2;
    size_t per_class = 4 + 4 * d + 4 * lower_tri;  // log_prior + mean + L
    size_t expected = 20 + (size_t)C * per_class;
    if ((size_t)nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;

    float *mean = malloc(sizeof(float) * d);
    float *L = malloc(sizeof(float) * lower_tri);
    float *z = malloc(sizeof(float) * d);
    float *diff = malloc(sizeof(float) * d);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        int best_c = -1;
        double best_ll = -1e300;

        for (int c = 0; c < C; c++) {
            const unsigned char *base = wb + 20 + c * per_class;
            float log_prior = *(float*)base;
            const float *mean_c = (float*)(base + 4);
            const float *L_c = (float*)(base + 4 + 4 * d);

            /* diff = xi - mean_c */
            for (int j = 0; j < d; j++) diff[j] = (float)xi[j] - mean_c[j];

            /* forward substitution: L z = diff */
            double log_diag_sum = 0.0;
            for (int row = 0; row < d; row++) {
                double s = diff[row];
                size_t row_start = (size_t)row * (row + 1) / 2;
                for (int col = 0; col < row; col++) {
                    s -= L_c[row_start + col] * z[col];
                }
                double diag = L_c[row_start + row];
                if (diag <= 0) { diag = 1e-12; }
                z[row] = s / diag;
                log_diag_sum += log(diag);
            }
            double quad = 0.0;
            for (int j = 0; j < d; j++) quad += (double)z[j] * z[j];
            double ll = (double)log_prior - 0.5 * quad - log_diag_sum;
            if (ll > best_ll) { best_ll = ll; best_c = c; }
        }
        unsigned char out = (unsigned char)best_c;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```