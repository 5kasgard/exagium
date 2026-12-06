```hypothesis
Family: label-gnb (Gaussian Naive Bayes with diagonal covariance).
Why: Optdigits pixels are ordinal (0–16) with distinct per-class intensity patterns (e.g., digit 1 has a vertical stroke, 0 a loop). GNB models per-class per-feature mean/variance, capturing this generatively, while label-linear uses a shared discriminative hyperplane. Inference is O(C·d) ≈ 640 FLOPs/item, comparable to linear's cost.
Failure: If dev accuracy ≤ label-linear (0.9613), the data favors discriminative shared-covariance modeling over generative diagonal-covariance.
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
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    d = card["input"]["bytes"]
    n = X.shape[0]

    # Tuning split: last 20% in file order
    n_tune = n // 5
    if n_tune > 0:
        X_train, X_tune = X[:-n_tune], X[-n_tune:]
        y_train, y_tune = y[:-n_tune], y[-n_tune:]
    else:
        X_train, y_train = X, y
        X_tune, y_tune = X[:0], y[:0]

    # Hyperparameter: variance smoothing floor
    alphas = [1e-6, 1e-4, 1e-3, 1e-2, 1e-1, 1.0]
    best_alpha = alphas[0]
    best_acc = -1.0

    for alpha in alphas:
        log_prior = np.zeros(C, np.float32)
        mu = np.zeros((C, d), np.float32)
        var = np.zeros((C, d), np.float32)
        for c in range(C):
            mask = (y_train == c)
            cnt = mask.sum()
            if cnt == 0:
                log_prior[c] = -100.0
                mu[c] = 0.0
                var[c] = 1.0
            else:
                log_prior[c] = np.log(cnt / len(y_train))
                Xc = X_train[mask].astype(np.float32)
                mu[c] = Xc.mean(axis=0)
                v = Xc.var(axis=0)
                var[c] = np.maximum(v, alpha)

        if len(y_tune) > 0:
            Xt = X_tune.astype(np.float32)
            scores = np.zeros((len(y_tune), C), np.float32)
            for c in range(C):
                diff = Xt - mu[c]
                scores[:, c] = log_prior[c] - 0.5 * np.sum(np.log(2 * np.pi * var[c]) + diff * diff / var[c], axis=1)
            pred = scores.argmax(axis=1)
            acc = (pred == y_tune).mean()
            if acc > best_acc:
                best_acc = acc
                best_alpha = alpha

    # Retrain on full data
    log_prior = np.zeros(C, np.float32)
    mu = np.zeros((C, d), np.float32)
    var = np.zeros((C, d), np.float32)
    for c in range(C):
        mask = (y == c)
        cnt = mask.sum()
        if cnt == 0:
            log_prior[c] = -100.0
            mu[c] = 0.0
            var[c] = 1.0
        else:
            log_prior[c] = np.log(cnt / len(y))
            Xc = X[mask].astype(np.float32)
            mu[c] = Xc.mean(axis=0)
            v = Xc.var(axis=0)
            var[c] = np.maximum(v, best_alpha)

    log_var = np.log(var)
    inv_var = 1.0 / var

    # Magic: 0x474E4231 ('GNB1' little-endian)
    out = struct.pack("<4i", 0x474E4231, d, C, 0)
    out += log_prior.astype("<f4").tobytes()
    out += mu.astype("<f4").tobytes()
    out += log_var.astype("<f4").tobytes()
    out += inv_var.astype("<f4").tobytes()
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
    if (nw < 16 || hd[0] != 0x474E4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d < 1) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 16 + 4L * C * (1 + 3L * d);
    if (nw != expected) { fprintf(stderr, "bad weights size %ld != %ld\n", nw, expected); return 3; }

    const float *log_prior = (const float *)(hd + 4);
    const float *mu = log_prior + C;
    const float *log_var = mu + (long)C * d;
    const float *inv_var = log_var + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    const float const_term = -0.5f * logf(2.0f * 3.14159265358979323846f);

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        float best_score = -1e30f;
        unsigned char best_class = 0;

        for (int c = 0; c < C; c++) {
            float score = log_prior[c];
            const float *mu_c = mu + (long)c * d;
            const float *log_var_c = log_var + (long)c * d;
            const float *inv_var_c = inv_var + (long)c * d;

            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mu_c[j];
                score += const_term - 0.5f * log_var_c[j] - 0.5f * diff * diff * inv_var_c[j];
            }

            if (score > best_score) {
                best_score = score;
                best_class = (unsigned char)c;
            }
        }
        put_rec(stdout, &best_class, 1);
    }
    return 0;
}
```