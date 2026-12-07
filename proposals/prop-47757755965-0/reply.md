```hypothesis
Family: label-lda (Linear Discriminant Analysis with shrinkage).
Why: Optdigits pixels are approximately Gaussian per class; LDA exploits shared covariance for a linear decision boundary that is statistically optimal under Gaussian assumption, often beating logistic regression on this type of data. Inference cost identical to label-linear (one matrix-vector multiply).
Failure: If dev accuracy ≤ 0.9613 (label-linear), the Gaussian assumption is too violated or shrinkage insufficient.
```
```python
import json, struct, sys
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
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    d = card["input"]["bytes"]
    C = card["classes"]
    n = len(X_bytes)
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d).astype(np.float64)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Tuning split: last 20% in file order
    val_start = int(0.8 * n)
    lambdas = [0.01, 0.1, 0.3, 0.5, 0.7, 0.9]
    best_lambda = 0.1
    best_acc = -1.0

    for lam in lambdas:
        X_tr, y_tr = X[:val_start], y[:val_start]
        X_val, y_val = X[val_start:], y[val_start:]
        if len(X_val) == 0:
            continue
        mean = X_tr.mean(axis=0)
        std = X_tr.std(axis=0)
        std[std == 0] = 1.0
        Z_tr = (X_tr - mean) / std
        Z_val = (X_val - mean) / std
        mu = np.zeros((C, d), dtype=np.float64)
        for c in range(C):
            mu[c] = Z_tr[y_tr == c].mean(axis=0)
        Sigma = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            diff = Z_tr[y_tr == c] - mu[c]
            Sigma += diff.T @ diff
        Sigma /= (len(X_tr) - C)
        trace = np.trace(Sigma)
        Sigma_shrunk = (1 - lam) * Sigma + lam * (trace / d) * np.eye(d)
        try:
            Sigma_inv = np.linalg.inv(Sigma_shrunk)
        except np.linalg.LinAlgError:
            continue
        W = Sigma_inv @ mu.T
        bias = np.zeros(C, dtype=np.float64)
        for c in range(C):
            bias[c] = -0.5 * mu[c] @ Sigma_inv @ mu[c] + np.log(np.sum(y_tr == c) / len(X_tr))
        scores = Z_val @ W + bias
        pred = scores.argmax(axis=1)
        acc = (pred == y_val).mean()
        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    # Retrain on all data
    mean = X.mean(axis=0)
    std = X.std(axis=0)
    std[std == 0] = 1.0
    Z = (X - mean) / std
    mu = np.zeros((C, d), dtype=np.float64)
    for c in range(C):
        mu[c] = Z[y == c].mean(axis=0)
    Sigma = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        diff = Z[y == c] - mu[c]
        Sigma += diff.T @ diff
    Sigma /= (n - C)
    trace = np.trace(Sigma)
    Sigma_shrunk = (1 - best_lambda) * Sigma + best_lambda * (trace / d) * np.eye(d)
    Sigma_inv = np.linalg.inv(Sigma_shrunk)
    W = Sigma_inv @ mu.T
    bias = np.zeros(C, dtype=np.float64)
    for c in range(C):
        bias[c] = -0.5 * mu[c] @ Sigma_inv @ mu[c] + np.log(np.sum(y == c) / n)

    magic = 0x4C444131  # 'LDA1'
    inv_std = 1.0 / std
    out = struct.pack("<3i", magic, d, C)
    out += mean.astype(np.float32).tobytes()
    out += inv_std.astype(np.float32).tobytes()
    out += W.astype(np.float32).ravel().tobytes()
    out += bias.astype(np.float32).tobytes()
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
    int32_t *hd = (int32_t *)wbuf;
    if (nw < 12 || hd[0] != 0x4C444131) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d <= 0 || C <= 0 || C > 256) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12L + 4L * d + 4L * d + 4L * d * C + 4L * C;
    if (nw != expected) { fprintf(stderr, "bad weights size: got %ld, expected %ld\n", nw, expected); return 3; }

    float *mean = (float *)(wbuf + 12);
    float *inv_std = mean + d;
    float *W = inv_std + d;
    float *bias = W + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scaled = malloc(sizeof(float) * d);
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            scaled[j] = (xi[j] - mean[j]) * inv_std[j];
        }
        for (int c = 0; c < C; c++) {
            float sum = bias[c];
            for (int j = 0; j < d; j++) {
                sum += scaled[j] * W[(long)j * C + c];
            }
            scores[c] = sum;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) {
            if (scores[c] > scores[best]) best = (unsigned char)c;
        }
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```