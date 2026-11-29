```hypothesis
Family: label-gnb (Gaussian Naive Bayes). The 64 ordinal pixel counts (0-16) are approximately conditionally independent given the digit class. GNB is extremely fast (O(d*C) per item) and often strong on this dataset. If dev accuracy is below 0.96 (label-linear's 0.9613), the conditional independence assumption is too lossy here.
```

```python
"""Gaussian Naive Bayes for label tasks with fixed-size ordinal byte items.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (seed 1), single thread. Chooses variance smoothing on tuning split (last 20%)."""
import json, math, struct, sys

import numpy as np

SEED = 1
SMOOTH_CANDIDATES = [1e-1, 1e-2, 1e-3, 1e-4, 1e-5]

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
    d, C = X.shape[1], card["classes"]
    n = X.shape[0]

    # tuning split: last 20% in file order
    split = int(0.8 * n)
    X_tr, y_tr = X[:split], y[:split]
    X_tu, y_tu = X[split:], y[split:]

    best_eps, best_acc = 1e-2, -1.0
    for eps in SMOOTH_CANDIDATES:
        # compute stats on training part
        priors = np.zeros(C, np.float64)
        means = np.zeros((C, d), np.float64)
        vars_ = np.zeros((C, d), np.float64)
        for c in range(C):
            mask = (y_tr == c)
            cnt = mask.sum()
            priors[c] = cnt / len(y_tr)
            if cnt:
                means[c] = X_tr[mask].mean(axis=0)
                vars_[c] = X_tr[mask].var(axis=0) + eps
            else:
                means[c] = 0.0
                vars_[c] = eps
        # evaluate on tuning part
        correct = 0
        log_priors = np.log(priors)
        log_vars = np.log(vars_)
        for xi, yi in zip(X_tu, y_tu):
            scores = log_priors.copy()
            for c in range(C):
                diff = xi.astype(np.float64) - means[c]
                scores[c] += -0.5 * np.sum(log_vars[c] + diff * diff / vars_[c])
            pred = int(np.argmax(scores))
            if pred == yi:
                correct += 1
        acc = correct / len(y_tu)
        if acc > best_acc:
            best_acc, best_eps = acc, eps

    # retrain on all data with best_eps
    priors = np.zeros(C, np.float64)
    means = np.zeros((C, d), np.float64)
    vars_ = np.zeros((C, d), np.float64)
    for c in range(C):
        mask = (y == c)
        cnt = mask.sum()
        priors[c] = cnt / n
        if cnt:
            means[c] = X[mask].mean(axis=0)
            vars_[c] = X[mask].var(axis=0) + best_eps
        else:
            means[c] = 0.0
            vars_[c] = best_eps

    # export weights: magic, d, C; then per class: log_prior, mean[d], var[d] (all float32)
    log_priors = np.log(priors).astype(np.float32)
    means = means.astype(np.float32)
    vars_ = vars_.astype(np.float32)
    magic = 0x474E4231  # 'GNB1'
    header = struct.pack("<3i", magic, d, C)
    body = log_priors.tobytes() + means.tobytes() + vars_.tobytes()
    open(sys.argv[4], "wb").write(header + body)

if __name__ == "__main__":
    main()
```

```c
/* Gaussian Naive Bayes for label tasks: ./infer weights.bin in.rec N
 * Input record: d bytes (ordinal 0..16). Output: one byte class index. */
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
    if (nw < 12 || hd[0] != 0x474E4231) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], C = hd[2];
    if (C < 1 || C > 256 || d != 64) { fprintf(stderr, "bad weights dims\n"); return 3; }
    long expected = 12 + (long)C * (1 + 2 * d) * 4;
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }

    const float *log_priors = (const float *)(hd + 3);
    const float *means = log_priors + C;
    const float *vars = means + (long)C * d;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float *scores = malloc(C * sizeof(float));

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }

        for (int c = 0; c < C; c++) {
            float sc = log_priors[c];
            const float *mc = means + (long)c * d;
            const float *vc = vars + (long)c * d;
            for (int j = 0; j < d; j++) {
                float diff = (float)xi[j] - mc[j];
                sc += -0.5f * (logf(vc[j]) + diff * diff / vc[j]);
            }
            scores[c] = sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (scores[c] > scores[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```