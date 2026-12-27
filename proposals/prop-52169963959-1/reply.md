```hypothesis
Family: label-anofeat — a logistic ("anomaly feature regression") model over 10 deterministic
per-window signal features: mean, std, mean/max |Δx|, mean/max |Δ²x|, max split-point mean
difference (level shift), max leave-one-out residual and max |x−median| (spikes), and
high-frequency energy ratio sqrt(mean Δ²x²)/std (frequency change). The card says the three
anomaly types are exactly spike, level shift, and frequency change, so hand-built detectors of
these phenomena should separate classes far better than a generic per-byte linear table, which
must learn temporal structure implicitly. Risk: if the injected anomalies are subtler than the
card implies, or noise defeats the feature detectors, this falls back to feature 2 (std) and
behaves like a weak linear model; a dev accuracy at or below label-linear (~0.90) would show it
does not help. Hyperparameters (L2, positive-class weight) chosen on the tuning split (last 20%
of train.in, file order) only, then refit on all train data.
```

```python
"""label-anofeat: logistic regression over deterministic anomaly-detection features.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (computed on decoded x = b*8/255 - 4): mean, std, mean|d1|, max|d1|, mean|d2|, max|d2|,
max split-point |mean(left)-mean(right)| (s in [8, n-8)), max leave-one-out residual,
max |x - median|, sqrt(mean d2^2)/(std+1e-9).  Weights file: b"AFR1", int32 F,
float32 mu[F], sd[F], w[F+1] (standardisation + logistic weights incl. bias)."""
import json, struct, sys

import numpy as np

SEED = 1
L2_GRID = (1e-3, 1e-2, 1e-1, 1.0)
PW_GRID = (1.0, 9.0)
ITERS, LR = 4000, 0.05


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = X.shape[1]
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    mean = x.mean(1)
    std = x.std(1)
    mad1 = np.abs(d1).mean(1); mxd1 = np.abs(d1).max(1)
    mad2 = np.abs(d2).mean(1); mxd2 = np.abs(d2).max(1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    split = np.zeros(len(x))
    for s in range(8, n - 7):
        ml = cs[:, s - 1] / s
        mr = (tot - cs[:, s - 1]) / (n - s)
        split = np.maximum(split, np.abs(ml - mr))
    ssum = x.sum(1)
    loo = np.abs(x - (ssum[:, None] - x) / (n - 1)).max(1)
    med = np.median(x, axis=1)
    medmax = np.abs(x - med[:, None]).max(1)
    hf = np.sqrt((d2 ** 2).mean(1)) / (std + 1e-9)
    return np.stack([mean, std, mad1, mxd1, mad2, mxd2, split, loo, medmax, hf], axis=1)


def fit(F, y, l2, pw):
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    Zc = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    w = np.zeros(Zc.shape[1])
    sw = np.where(y == 1, pw, 1.0)
    m = np.zeros_like(w); v = np.zeros_like(w)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-Zc @ w))
        g = Zc.T @ (sw * (p - y)) / sw.sum() + l2 * np.concatenate([w[:-1], [0.0]])
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    ntr = int(len(y) * 4 // 5)  # tuning split = last 20% of train.in, file order
    best, best_acc = None, -1.0
    for l2 in L2_GRID:
        for pw in PW_GRID:
            mu, sd, w = fit(F[:ntr], y[:ntr], l2, pw)
            sc = (F[ntr:] - mu) / sd @ w[:-1] + w[-1]
            acc = float(((sc > 0) == (y[ntr:] == 1)).mean())
            if acc > best_acc + 1e-12:
                best, best_acc = (l2, pw), acc
    mu, sd, w = fit(F, y, best[0], best[1])
    out = b"AFR1" + struct.pack("<i", F.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the same 10 anomaly features per 64-byte window (any length >= 8 works),
 * standardises, applies the logistic weight vector, and emits 1 byte: 1 if score > 0.
 * Weights: b"AFR1", int32 F, float32 mu[F], sd[F], w[F+1] (last = bias). */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || memcmp(wb, "AFR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F; memcpy(&F, wb + 4, 4);
    if (F < 1 || F > 64 || nw != 12L * F + 12) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        long n = k;
        if (n < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double *v = malloc(n * sizeof(double));
        double *dd1 = malloc((n - 1) * sizeof(double));
        double *dd2 = malloc((n > 2 ? n - 2 : 1) * sizeof(double));
        double *srt = malloc(n * sizeof(double));
        if (!v || !dd1 || !dd2 || !srt) { fprintf(stderr, "oom\n"); return 3; }
        double sum = 0.0;
        for (long j = 0; j < n; j++) { v[j] = r[j] * (8.0 / 255.0) - 4.0; sum += v[j]; }
        double mean = sum / n, var = 0.0;
        for (long j = 0; j < n; j++) var += (v[j] - mean) * (v[j] - mean);
        double std = sqrt(var / n);
        for (long j = 0; j + 1 < n; j++) dd1[j] = v[j + 1] - v[j];
        for (long j = 0; j + 2 < n; j++) dd2[j] = v[j + 2] - 2.0 * v[j + 1] + v[j];
        double mad1 = 0, mxd1 = 0, mad2 = 0, mxd2 = 0, se2 = 0;
        for (long j = 0; j + 1 < n; j++) { double a = fabs(dd1[j]); mad1 += a; if (a > mxd1) mxd1 = a; }
        mad1 /= (n - 1);
        for (long j = 0; j + 2 < n; j++) { double a = fabs(dd2[j]); mad2 += a; if (a > mxd2) mxd2 = a; se2 += dd2[j] * dd2[j]; }
        mad2 /= (n > 2 ? n - 2 : 1);
        double split = 0.0;
        for (long s = 8; s + 8 <= n; s++) {
            double ml = 0, mr = 0;
            for (long j = 0; j < s; j++) ml += v[j];
            for (long j = s; j < n; j++) mr += v[j];
            double a = fabs(ml / s - mr / (n - s));
            if (a > split) split = a;
        }
        double loo = 0.0;
        for (long j = 0; j < n; j++) {
            double a = fabs(v[j] - (sum - v[j]) / (n - 1));
            if (a > loo) loo = a;
        }
        memcpy(srt, v, n * sizeof(double));
        qsort(srt, n, sizeof(double), cmpd);
        double med = n % 2 ? srt[n / 2] : 0.5 * (srt[n / 2 - 1] + srt[n / 2]);
        double medmax = 0.0;
        for (long j = 0; j < n; j++) { double a = fabs(v[j] - med); if (a > medmax) medmax = a; }
        double hf = sqrt(se2 / (n > 2 ? n - 2 : 1)) / (std + 1e-9);
        double feat[10] = {mean, std, mad1, mxd1, mad2, mxd2, split, loo, medmax, hf};
        double score = w[F];
        for (int f = 0; f < F && f < 10; f++) score += w[f] * ((feat[f] - mu[f]) / sd[f]);
        unsigned char out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
        free(v); free(dd1); free(dd2); free(srt);
    }
    return 0;
}
```