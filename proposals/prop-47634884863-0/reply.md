```hypothesis
label-lda: Linear Discriminant Analysis with shared covariance and per-class priors. The ordinal pixel features (0-16) are approximately Gaussian per class, making LDA a strong generative baseline. Regularization strength is tuned on the last 20% of training data. If it fails to beat label-linear, the shared-covariance assumption is too restrictive for this task.
```

```python
import json, struct, sys, os
import numpy as np

# Ensure single-threaded BLAS
os.environ['OMP_NUM_THREADS'] = '1'
os.environ['MKL_NUM_THREADS'] = '1'
os.environ['OPENBLAS_NUM_THREADS'] = '1'

def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out

def main():
    card = json.load(open(sys.argv[1]))
    X_bytes = b"".join(records(sys.argv[2]))
    d = card["input"]["bytes"]
    X = np.frombuffer(X_bytes, dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = X.shape[0]
    # tuning split: last 20% in file order
    tune_size = n // 5
    train_idx = np.arange(n - tune_size)
    tune_idx = np.arange(n - tune_size, n)
    
    X_train, y_train = X[train_idx], y[train_idx]
    X_tune, y_tune = X[tune_idx], y[tune_idx]
    
    classes = np.arange(C)
    # Grid of regularization parameters
    lambdas = [1e-6, 1e-4, 1e-2, 1e-1, 1.0, 10.0]
    best_acc = -1.0
    best_lambda = lambdas[0]
    
    # Compute class means and within-class scatter on training portion
    mu = np.zeros((C, d), dtype=np.float64)
    for c in classes:
        mask = (y_train == c)
        if np.any(mask):
            mu[c] = X_train[mask].mean(axis=0)
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        mask = (y_train == c)
        if np.any(mask):
            diff = X_train[mask] - mu[c]
            Sw += diff.T @ diff
    prior = np.array([(y_train == c).sum() for c in classes], dtype=np.float64)
    prior = prior / prior.sum()
    
    for lam in lambdas:
        # Regularize: Sw + lambda * I * (trace(Sw)/d)
        scale = np.trace(Sw) / d + 1e-12
        Sw_reg = Sw + lam * scale * np.eye(d)
        try:
            W = np.linalg.solve(Sw_reg, mu.T)  # (d, C)
        except np.linalg.LinAlgError:
            W = np.linalg.pinv(Sw_reg) @ mu.T
        bias = -0.5 * np.diag(mu @ W) + np.log(prior + 1e-12)
        scores = X_tune.astype(np.float64) @ W + bias
        pred = np.argmax(scores, axis=1)
        acc = (pred == y_tune).mean()
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam
    
    # Retrain on all data with best_lambda
    mu_all = np.zeros((C, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        if np.any(mask):
            mu_all[c] = X[mask].mean(axis=0)
    Sw_all = np.zeros((d, d), dtype=np.float64)
    for c in classes:
        mask = (y == c)
        if np.any(mask):
            diff = X[mask] - mu_all[c]
            Sw_all += diff.T @ diff
    prior_all = np.array([(y == c).sum() for c in classes], dtype=np.float64)
    prior_all = prior_all / prior_all.sum()
    
    scale = np.trace(Sw_all) / d + 1e-12
    Sw_reg = Sw_all + best_lambda * scale * np.eye(d)
    try:
        W_final = np.linalg.solve(Sw_reg, mu_all.T)
    except np.linalg.LinAlgError:
        W_final = np.linalg.pinv(Sw_reg) @ mu_all.T
    bias_final = -0.5 * np.diag(mu_all @ W_final) + np.log(prior_all + 1e-12)
    
    # Write weights.bin: magic, d, C, W (d*C float32), bias (C float32)
    magic = 0x4C444131  # "LDA1" little-endian
    out = struct.pack("<3i", magic, d, C)
    out += W_final.astype('<f4').tobytes()
    out += bias_final.astype('<f4').tobytes()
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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = *(uint32_t*)wb;
    if (magic != 0x4C444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int32_t d = *(int32_t*)(wb + 4);
    int32_t C = *(int32_t*)(wb + 8);
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)d * C * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float*)(wb + 12);
    const float *bias = (const float*)(wb + 12 + (long)d * C * 4);
    
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = bias[c];
        for (int j = 0; j < d; j++) {
            float xj = (float)xi[j];
            const float *wj = W + (long)j * C;
            for (int c = 0; c < C; c++) {
                scores[c] += xj * wj[c];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```