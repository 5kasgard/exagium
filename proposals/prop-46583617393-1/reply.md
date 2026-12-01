```hypothesis
Family: label-lda (Linear Discriminant Analysis with ridge regularization).
Why: Opendigits pixels are roughly Gaussian per class; LDA is a classic strong baseline for digit recognition, yielding a linear decision boundary with principled class priors and shared covariance. It has only one hyperparameter (ridge λ), tuned on the last 20% of train.in, then refit on all data. Inference is a single 10×64 matrix-vector multiply per item – far cheaper than label-linear's per-byte lookup tables.
Failure signal: If dev accuracy ≤ 0.9613 (label-linear), the Gaussian assumption is too restrictive for this dataset.
```

```python
import json, math, struct, sys
import numpy as np

SEED = 1
np.random.seed(SEED)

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
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(n, d).astype(np.float64)
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)

    # Tuning split: last 20% in file order
    split = int(n * 0.8)
    X_tr, X_tu = X[:split], X[split:]
    y_tr, y_tu = y[:split], y[split:]

    lambdas = [1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    best_acc = -1.0
    best_lam = lambdas[0]
    best_W = None
    best_b = None

    for lam in lambdas:
        # Class statistics on training split
        mu = np.zeros((C, d), dtype=np.float64)
        priors = np.zeros(C, dtype=np.float64)
        for c in range(C):
            m = (y_tr == c)
            if m.any():
                mu[c] = X_tr[m].mean(axis=0)
                priors[c] = m.mean()
        # Pooled covariance
        Sw = np.zeros((d, d), dtype=np.float64)
        for c in range(C):
            m = (y_tr == c)
            Xc = X_tr[m]
            if len(Xc) > 1:
                diff = Xc - mu[c]
                Sw += diff.T @ diff
        Sw /= (len(X_tr) - C)
        Sw_reg = Sw + lam * np.eye(d)
        try:
            L = np.linalg.cholesky(Sw_reg)
            inv_Sw = np.linalg.inv(L.T) @ np.linalg.inv(L)
        except np.linalg.LinAlgError:
            inv_Sw = np.linalg.pinv(Sw_reg)
        W = inv_Sw @ mu.T          # (d, C)
        b = np.zeros(C, dtype=np.float64)
        for c in range(C):
            b[c] = -0.5 * mu[c] @ W[:, c] + math.log(priors[c] + 1e-12)
        # Evaluate on tuning split
        scores = X_tu @ W + b
        acc = (np.argmax(scores, axis=1) == y_tu).mean()
        if acc > best_acc:
            best_acc = acc
            best_lam = lam
            best_W = W
            best_b = b

    # Refit on full training set
    mu = np.zeros((C, d), dtype=np.float64)
    priors = np.zeros(C, dtype=np.float64)
    for c in range(C):
        m = (y == c)
        mu[c] = X[m].mean(axis=0)
        priors[c] = m.mean()
    Sw = np.zeros((d, d), dtype=np.float64)
    for c in range(C):
        m = (y == c)
        Xc = X[m]
        if len(Xc) > 1:
            diff = Xc - mu[c]
            Sw += diff.T @ diff
    Sw /= (n - C)
    Sw_reg = Sw + best_lam * np.eye(d)
    try:
        L = np.linalg.cholesky(Sw_reg)
        inv_Sw = np.linalg.inv(L.T) @ np.linalg.inv(L)
    except np.linalg.LinAlgError:
        inv_Sw = np.linalg.pinv(Sw_reg)
    W = inv_Sw @ mu.T
    b = np.zeros(C, dtype=np.float64)
    for c in range(C):
        b[c] = -0.5 * mu[c] @ W[:, c] + math.log(priors[c] + 1e-12)

    # Write weights.bin: magic, d, C, then W (C×d row-major), then b (C)
    magic = 0x4C444101  # "LDA1"
    out = struct.pack("<3i", magic, d, C)
    out += best_W.T.astype(np.float32).tobytes()  # (C, d)
    out += best_b.astype(np.float32).tobytes()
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
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t *hd = (int32_t *)wb;
    if (hd[0] != 0x4C444101) { fprintf(stderr, "bad weights magic\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (d != 64 || C != 10) { fprintf(stderr, "bad dimensions\n"); return 3; }
    long expected = 12 + (long)C * d * 4 + (long)C * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *W = (float *)(wb + 12);
    float *b = (float *)(wb + 12 + (long)C * d * 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != (uint32_t)d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) scores[c] = b[c];
        for (int j = 0; j < d; j++) {
            float xval = (float)xi[j];
            for (int c = 0; c < C; c++) {
                scores[c] += xval * W[(long)c * d + j];
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```