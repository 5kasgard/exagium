```hypothesis
Family: label-lda (Linear Discriminant Analysis). LDA models each class as a Gaussian with a shared covariance matrix, yielding a linear decision boundary that exploits feature correlations. On optdigits (8×8 pixel counts 0–16) the ordinal features are roughly Gaussian and LDA often outperforms logistic regression (label-linear) while keeping identical inference cost (one dot product per class). We tune the covariance regularization on the last 20% of train.in. If LDA does not beat label-linear on dev, it indicates the shared-covariance Gaussian assumption is too restrictive for this data.
```

```python
import json, struct, sys
import numpy as np

def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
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
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Split: last 20% for tuning (file order)
    split = int(n * 0.8)
    X_train, X_val = X[:split], X[split:]
    y_train, y_val = y[:split], y[split:]

    # Hyperparameter grid for covariance regularization
    lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    best_acc = -1.0
    best_lambda = lambdas[0]

    for lam in lambdas:
        # Class means
        mu = np.zeros((C, d), dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            if mask.any():
                mu[c] = X_train[mask].mean(axis=0)
        # Pooled covariance
        Sigma = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            mask = (y_train == c)
            if mask.any():
                diff = X_train[mask] - mu[c]
                Sigma += diff.T @ diff
        Sigma /= (len(X_train) - C)
        # Regularize
        Sigma += lam * np.eye(d)
        # Invert
        try:
            Sigma_inv = np.linalg.inv(Sigma)
        except np.linalg.LinAlgError:
            Sigma_inv = np.linalg.pinv(Sigma)
        # Weights and biases
        W = np.zeros((C, d), dtype=np.float64)
        b = np.zeros(C, dtype=np.float64)
        priors = np.bincount(y_train, minlength=C) / len(y_train)
        for c in range(C):
            W[c] = Sigma_inv @ mu[c]
            b[c] = -0.5 * mu[c] @ Sigma_inv @ mu[c] + np.log(priors[c] + 1e-12)
        # Validate
        scores = X_val.astype(np.float64) @ W.T + b
        preds = scores.argmax(axis=1)
        acc = (preds == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    # Retrain on full data with best lambda
    lam = best_lambda
    mu = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            mu[c] = X[mask].mean(axis=0)
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        mask = (y == c)
        if mask.any():
            diff = X[mask] - mu[c]
            Sigma += diff.T @ diff
    Sigma /= (n - C)
    Sigma += lam * np.eye(d)
    try:
        Sigma_inv = np.linalg.inv(Sigma)
    except np.linalg.LinAlgError:
        Sigma_inv = np.linalg.pinv(Sigma)
    W = np.zeros((C, d), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    priors = np.bincount(y, minlength=C) / n
    for c in range(C):
        W[c] = Sigma_inv @ mu[c]
        b[c] = -0.5 * mu[c] @ Sigma_inv @ mu[c] + np.log(priors[c] + 1e-12)

    # Write weights.bin: magic, d, C, W[C*d] row-major float32, b[C] float32
    magic = 0x4C444131  # 'LDA1'
    out = struct.pack("<3i", magic, d, C)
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
    if (C < 1 || C > 256 || nw != 12 + 4L * ((long)C * d + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(hd + 3);
    const float *b = W + (long)C * d;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) {
            float sum = b[c];
            const float *w = W + (long)c * d;
            for (int j = 0; j < d; j++) sum += xi[j] * w[j];
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```