```hypothesis
Family: "label-anomalyfeat" — a handcrafted feature extractor + logistic regression tuned for injected
anomalies in noisy sinusoid windows. Ten interpretable features (max/mean |first diff|, max |second diff|
for spikes, first/second-half mean shift for level shifts, sign-change count of the first difference for
frequency changes, population std, max deviation from window median, max residual after removing the best
linear trend, peak-to-peak, |slope|) are standardized on train and fed to L2-regularized logistic regression
trained by deterministic full-batch gradient descent; the decision threshold is tuned on the card's tuning
split (last 20% of train.in, file order) and stored in the weights. Anomalies here are structural events
(a single spike, a level shift, a changed frequency) that 64 independent per-byte tables (label-linear)
can only see as scattered evidence, so a few global shape statistics should separate the classes with far
fewer parameters. Falsification: if dev accuracy of this family does not exceed the label-linear dev
accuracy (or match it at clearly lower per-item cost), the hypothesis is wrong.
```

```python
"""label-anomalyfeat: handcrafted anomaly-shape features + logistic regression for fixed-size byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless, single thread)
Features (float64, computed from raw bytes y = x*8/255 - 4):
 0 max|first diff|           1 mean|first diff|        2 max|second diff|
 3 |mean(y2nd half)-mean(y1st half)|                    4 population std
 5 max|y - median|           6 max|residual vs best linear trend|
 7 sign-change count of first diff                      8 peak-to-peak
 9 |linear slope|
Standardized by train mean/std; L2 logistic regression, full-batch GD. Decision threshold tuned on the
tuning split (last 20% of train.in rows, file order) only, then the model is refit on all of train.
Weights: int32 magic 0x31464E41, int32 F; float32 mu[F], sd[F], w[F], b, thr."""
import json, struct, sys

import numpy as np

MAGIC = 0x31464E41
F = 10
ITERS, LR, L2 = 4000, 0.5, 1e-3


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    d = X.shape[1]
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(y, axis=1)
    d2 = np.diff(d1, axis=1)
    med = np.median(y, axis=1, keepdims=True)
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    slope = (y * t).sum(1) / (t * t).sum()
    resid = y - slope[:, None] * t
    s = np.sign(d1)
    nchg = (s[:, 1:] != s[:, :-1]).sum(1)
    h = d // 2
    half = np.abs(y[:, h:].mean(1) - y[:, :h].mean(1)) if h > 0 else np.zeros(len(y))
    return np.stack([
        np.abs(d1).max(1), np.abs(d1).mean(1), np.abs(d2).max(1),
        half, y.std(1), np.abs(y - med).max(1), np.abs(resid).max(1),
        nchg.astype(np.float64), y.max(1) - y.min(1), np.abs(slope),
    ], axis=1)


def fit(Z, y, iters):
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    for _ in range(iters):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y)
        w -= LR * (g @ Z / n + L2 * w)
        b -= LR * g.mean()
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    ylab = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Fmat = features(X)
    mu = Fmat.mean(0)
    sd = Fmat.std(0)
    sd[sd == 0] = 1.0
    Z = (Fmat - mu) / sd
    n = len(Z)
    n_tune = n - (4 * n) // 5  # last 20% of train.in, file order
    Zt, yt = Z[n - n_tune:], ylab[n - n_tune:]

    w, b = fit(Z, ylab, ITERS)
    sc_tune = Zt @ w + b
    best_thr, best_acc = 0.0, -1.0
    for thr in np.arange(-3.0, 3.0001, 0.01):
        acc = ((sc_tune > thr).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)

    out = struct.pack("<2i", MAGIC, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomalyfeat: ./infer weights.bin in.rec N
 * Recomputes the 10 shape features per 64-byte window, standardizes, scores with stored logistic
 * weights, and emits one byte: 1 if score > threshold else 0. Format: see train.py. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define NF 10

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static double sgn(double v) { return (v > 0) - (v < 0); }

static void features(const unsigned char *x, int d, double *f) {
    double *y = malloc(sizeof(double) * d);
    for (int j = 0; j < d; j++) y[j] = x[j] * (8.0 / 255.0) - 4.0;
    int m1 = d - 1, m2 = d - 2;
    double *d1 = malloc(sizeof(double) * (m1 > 0 ? m1 : 1));
    double *d2 = malloc(sizeof(double) * (m2 > 0 ? m2 : 1));
    for (int j = 0; j < m1; j++) d1[j] = y[j + 1] - y[j];
    for (int j = 0; j < m2; j++) d2[j] = d1[j + 1] - d1[j];
    double maxa1 = 0, meana1 = 0, maxa2 = 0, nchg = 0;
    for (int j = 0; j < m1; j++) {
        double a = fabs(d1[j]); if (a > maxa1) maxa1 = a; meana1 += a;
        if (j + 1 < m1 && sgn(d1[j]) != sgn(d1[j + 1])) nchg += 1.0;
    }
    meana1 = m1 ? meana1 / m1 : 0.0;
    for (int j = 0; j < m2; j++) { double a = fabs(d2[j]); if (a > maxa2) maxa2 = a; }
    int h = d / 2;
    double s1 = 0, s2 = 0;
    for (int j = 0; j < h; j++) s1 += y[j];
    for (int j = h; j < d; j++) s2 += y[j];
    double half = h ? fabs(s2 / (d - h) - s1 / h) : 0.0;
    double mean = 0, mn = y[0], mx = y[0];
    for (int j = 0; j < d; j++) { mean += y[j]; if (y[j] < mn) mn = y[j]; if (y[j] > mx) mx = y[j]; }
    mean /= d;
    double var = 0;
    for (int j = 0; j < d; j++) var += (y[j] - mean) * (y[j] - mean);
    var /= d;
    double *ys = malloc(sizeof(double) * d);
    memcpy(ys, y, sizeof(double) * d);
    qsort(ys, d, sizeof(double), cmpd);
    double med = (d % 2) ? ys[d / 2] : 0.5 * (ys[d / 2 - 1] + ys[d / 2]);
    double maxdm = 0;
    for (int j = 0; j < d; j++) { double a = fabs(y[j] - med); if (a > maxdm) maxdm = a; }
    double tsum = 0, ys_ = 0;
    for (int j = 0; j < d; j++) { double t = j - (d - 1) / 2.0; tsum += t * t; ys_ += y[j] * t; }
    double slope = tsum ? ys_ / tsum : 0.0;
    double maxres = 0;
    for (int j = 0; j < d; j++) {
        double t = j - (d - 1) / 2.0;
        double a = fabs(y[j] - slope * t); if (a > maxres) maxres = a;
    }
    f[0] = maxa1; f[1] = meana1; f[2] = maxa2; f[3] = half; f[4] = sqrt(var);
    f[5] = maxdm; f[6] = maxres; f[7] = nchg; f[8] = mx - mn; f[9] = fabs(slope);
    free(y); free(d1); free(d2); free(ys);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || !(wb[0] == 0x41 && wb[1] == 0x4E && wb[2] == 0x46 && wb[3] == 0x31)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (F != NF || nw != 8 + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F;
    float b, thr;
    memcpy(&b, w + F, 4); memcpy(&thr, w + F + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        double s = b;
        for (int j = 0; j < NF; j++) {
            double sdj = sd[j] != 0.0f ? sd[j] : 1.0f;
            s += w[j] * ((f[j] - mu[j]) / sdj);
        }
        unsigned char out = s > thr ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```