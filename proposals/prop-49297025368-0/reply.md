```hypothesis
Family: label-qda (diagonal Quadratic Discriminant Analysis). 
Why: Optdigits pixels are ordinal (0–16) and class-conditional variances differ markedly (e.g., digit 1 has many near-zero pixels with low variance; digit 8 is more variable). Linear logistic regression (label-linear) only exploits mean differences via weights; QDA adds per-class per-feature variance, giving a richer decision boundary at nearly the same inference cost (O(d·C) arithmetic vs. table lookups). The model is tiny (~8 KiB weights), so it should be cache-friendly and fast. 
Failure signal: If dev accuracy ≤ 0.9613 (label-linear) or Ir/item ≥ 6000, the Gaussian assumption or variance estimation hurts more than it helps.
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
    X_bytes = records(sys.argv[2])
    y_bytes = records(sys.argv[3])
    X = np.frombuffer(b"".join(X_bytes), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in y_bytes], dtype=np.int64)
    d = card["input"]["bytes"]
    C = card["classes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_tune = n // 5
    X_tr, X_te = X[:-n_tune], X[-n_tune:]
    y_tr, y_te = y[:-n_tune], y[-n_tune:]

    eps_candidates = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0, 10.0]
    best_eps, best_acc = eps_candidates[0], -1.0

    for eps in eps_candidates:
        mu = np.zeros((d, C), np.float64)
        var = np.zeros((d, C), np.float64)
        prior = np.zeros(C, np.float64)
        for c in range(C):
            m = (y_tr == c)
            Xc = X_tr[m].astype(np.float64)
            prior[c] = m.sum() / len(y_tr)
            if Xc.shape[0]:
                mu[:, c] = Xc.mean(axis=0)
                var[:, c] = Xc.var(axis=0) + eps
            else:
                var[:, c] = eps
        log_prior = np.log(prior + 1e-12)
        log_var = np.log(var)
        prec = 1.0 / var

        correct = 0
        for i in range(len(X_te)):
            x = X_te[i].astype(np.float64)
            scores = log_prior.copy()
            for c in range(C):
                diff = x - mu[:, c]
                scores[c] += -0.5 * np.sum(diff * diff * prec[:, c] + log_var[:, c])
            if np.argmax(scores) == y_te[i]:
                correct += 1
        acc = correct / len(X_te)
        if acc > best_acc:
            best_acc, best_eps = acc, eps

    # Retrain on all data with best_eps
    mu = np.zeros((d, C), np.float64)
    var = np.zeros((d, C), np.float64)
    prior = np.zeros(C, np.float64)
    for c in range(C):
        m = (y == c)
        Xc = X[m].astype(np.float64)
        prior[c] = m.sum() / n
        if Xc.shape[0]:
            mu[:, c] = Xc.mean(axis=0)
            var[:, c] = Xc.var(axis=0) + best_eps
        else:
            var[:, c] = best_eps
    log_prior = np.log(prior + 1e-12)
    log_var = np.log(var)
    prec = 1.0 / var

    # Write weights: magic, d, C; then mu[d][C], prec[d][C], log_var[d][C], log_prior[C] (all float32 LE)
    MAGIC = 0x51444131  # "QDA1"
    out = struct.pack("<3i", MAGIC, d, C)
    out += mu.astype(np.float32).ravel().tobytes()
    out += prec.astype(np.float32).ravel().tobytes()
    out += log_var.astype(np.float32).ravel().tobytes()
    out += log_prior.astype(np.float32).tobytes()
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
    if (nw < 12 || hd[0] != 0x51444131) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256) { fprintf(stderr, "bad classes\n"); return 3; }
    long expected = 12 + 4L * ((long)d * C * 3 + C);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld vs %ld\n", nw, expected); return 3; }

    const float *mu = (const float *)(hd + 3);
    const float *prec = mu + (long)d * C;
    const float *log_var = prec + (long)d * C;
    const float *log_prior = log_var + (long)d * C;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(sizeof(float) * C);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) scores[c] = log_prior[c];

        for (int j = 0; j < d; j++) {
            float xv = (float)xi[j];
            for (int c = 0; c < C; c++) {
                long idx = (long)j * C + c;
                float diff = xv - mu[idx];
                scores[c] += -0.5f * (diff * diff * prec[idx] + log_var[idx]);
            }
        }

        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```