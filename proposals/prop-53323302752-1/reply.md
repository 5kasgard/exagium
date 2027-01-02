```hypothesis
Family: Regularized Diagonal Quadratic Discriminant Analysis (R-DQDA). Optdigits pixels exhibit class-dependent variances (e.g., digit 1 is sparse, 8 is dense); diagonal QDA models this with per-class variances while LDA forces sharing. Shrinkage toward global variance prevents overfitting on ~286 samples/class. Inference evaluates 10×(64 quad + 64 linear) FLOPs, targeting ~2500 Ir/item. Failure if dev accuracy < 0.97 (below label-mlp16) or cost > 5000 Ir/item.
```
```python
import json, struct, sys
import numpy as np

SEED = 1
LAMBDA_GRID = [1e-4, 1e-3, 1e-2, 0.1, 1.0, 10.0]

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

    split = int(n * 0.8)
    X_tr, X_tune = X[:split], X[split:]
    y_tr, y_tune = y[:split], y[split:]

    X_tr_f = X_tr.astype(np.float32)
    global_var = X_tr_f.var(axis=0) + 1e-8

    best_lambda = LAMBDA_GRID[0]
    best_acc = -1.0

    for lam in LAMBDA_GRID:
        means = np.zeros((C, d), np.float32)
        vars_ = np.zeros((C, d), np.float32)
        priors = np.zeros(C, np.float32)

        for c in range(C):
            mask = (y_tr == c)
            n_c = mask.sum()
            if n_c == 0:
                means[c] = 0
                vars_[c] = global_var
                priors[c] = 1e-9
                continue
            X_c = X_tr_f[mask]
            means[c] = X_c.mean(axis=0)
            vars_[c] = (X_c.var(axis=0) * n_c + lam * global_var) / (n_c + lam)
            priors[c] = n_c / len(y_tr)

        w2 = -0.5 / vars_
        w1 = means / vars_
        w0 = -0.5 * np.sum(means * means / vars_ + np.log(vars_), axis=1) + np.log(priors + 1e-12)

        X_tune_f = X_tune.astype(np.float32)
        X_tune_sq = X_tune_f * X_tune_f
        scores = np.zeros((len(X_tune), C), np.float32)
        for c in range(C):
            scores[:, c] = X_tune_sq @ w2[c] + X_tune_f @ w1[c] + w0[c]
        pred = scores.argmax(axis=1)
        acc = (pred == y_tune).mean()

        if acc > best_acc:
            best_acc = acc
            best_lambda = lam

    X_f = X.astype(np.float32)
    global_var = X_f.var(axis=0) + 1e-8
    means = np.zeros((C, d), np.float32)
    vars_ = np.zeros((C, d), np.float32)
    priors = np.zeros(C, np.float32)

    for c in range(C):
        mask = (y == c)
        n_c = mask.sum()
        if n_c == 0:
            means[c] = 0
            vars_[c] = global_var
            priors[c] = 1e-9
            continue
        X_c = X_f[mask]
        means[c] = X_c.mean(axis=0)
        vars_[c] = (X_c.var(axis=0) * n_c + best_lambda * global_var) / (n_c + best_lambda)
        priors[c] = n_c / n

    w2 = -0.5 / vars_
    w1 = means / vars_
    w0 = -0.5 * np.sum(means * means / vars_ + np.log(vars_), axis=1) + np.log(priors + 1e-12)

    magic = 0x44514441
    out = struct.pack("<3i", magic, d, C)
    out += w2.astype("<f4").tobytes()
    out += w1.astype("<f4").tobytes()
    out += w0.astype("<f4").tobytes()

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x44514441) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64 || nw != 12 + 4L * ((long)C * d * 2 + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *w2 = (const float *)(hd + 3);
    const float *w1 = w2 + (long)C * d;
    const float *w0 = w1 + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float sum = w0[c];
            const float *w2c = w2 + (long)c * d;
            const float *w1c = w1 + (long)c * d;
            for (int j = 0; j < d; j++) {
                float xj = xi[j];
                sum += w2c[j] * xj * xj + w1c[j] * xj;
            }
            scores[c] = sum;
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```