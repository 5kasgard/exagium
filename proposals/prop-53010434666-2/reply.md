```hypothesis
label-anofeat: hand-crafted time/frequency features (mean, std, spike size, level shift, lag-1 autocorrelation, 8-bin sinusoidal energy, spectral concentration) feeding an L2-regularized logistic regression with class weighting and a training-chosen threshold.
Noisy sinusoid windows make anomalies break spectral purity and local smoothness; these features capture spikes, level shifts and frequency changes directly, unlike a raw byte-linear model. Fails if dev accuracy is not clearly above label-linear (~0.97) or if the train/dev gap exceeds ~2%.
```

```python
"""label-anofeat: deterministic time/frequency feature extractor + calibrated logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (stdlib + numpy only)"""
import json, math, struct, sys

import numpy as np

MAGIC = 0x414E4F4D          # 'ANOM'
LR = 0.2
MAX_ITER = 3000
TOL = 1e-7
LAMBDA_GRID = [1e-4, 1e-3, 1e-2]


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats_np(X):
    # X: (n, 64) uint8 -> approximate float samples
    v = (X.astype(np.float64) / 255.0) * 8.0 - 4.0
    n = v.shape[0]
    mean = v.mean(axis=1)
    dev = v - mean[:, None]
    std = np.sqrt((dev * dev).mean(axis=1))
    max_dev = np.abs(dev).max(axis=1)
    d1 = np.abs(np.diff(v, axis=1))
    max_diff = d1.max(axis=1)
    mean_abs_diff = d1.mean(axis=1)
    level_shift = v[:, :32].mean(axis=1) - v[:, 32:].mean(axis=1)
    min_v = v.min(axis=1)
    max_v = v.max(axis=1)
    range_v = max_v - min_v
    denom = (dev * dev).sum(axis=1)
    acf_num = (dev[:, :-1] * dev[:, 1:]).sum(axis=1)
    acf_lag1 = np.where(denom > 0, acf_num / np.maximum(denom, 1e-12), 0.0)
    idx = np.arange(64)[None, :]
    E = np.zeros((n, 8), dtype=np.float64)
    total_E = np.zeros(n, dtype=np.float64)
    for m in range(8):
        ang = 2.0 * math.pi * (m + 1) / 32.0
        C = (v * np.cos(ang * idx)).sum(axis=1)
        S = (v * np.sin(ang * idx)).sum(axis=1)
        Em = C * C + S * S
        E[:, m] = Em
        total_E += Em
    peak_E = E.max(axis=1)
    peak_ratio = np.where(total_E > 0, peak_E / np.maximum(total_E, 1e-12), 0.0)
    F = [mean, std, max_dev, max_diff, mean_abs_diff, level_shift, acf_lag1,
         min_v, max_v, range_v]
    for m in range(8):
        F.append(E[:, m])
    F.append(peak_ratio)
    F.append(total_E)
    return np.stack(F, axis=1)


def sigmoid(z):
    return 1.0 / (1.0 + np.exp(-np.clip(z, -60.0, 60.0)))


def train_logreg(X, y, lam, pos_weight):
    n, p = X.shape
    Xb = np.concatenate([X, np.ones((n, 1))], axis=1)
    w = np.zeros(p + 1)
    cw = np.where(y == 1, pos_weight, 1.0).astype(np.float64)
    for _ in range(MAX_ITER):
        z = Xb @ w
        pr = sigmoid(z)
        grad = (Xb.T @ (cw * (pr - y))) / n
        grad[:-1] += lam * w[:-1]
        step = LR * grad
        w -= step
        if np.max(np.abs(step)) < TOL:
            break
    return w


def acc_at(X, y, w, thr):
    s = X @ w[:-1] + w[-1]
    pred = (s > thr).astype(np.int64)
    return float((pred == y).mean())


def choose_threshold(X, y, w):
    s = X @ w[:-1] + w[-1]
    order = np.argsort(s, kind="mergesort")
    ss = s[order]
    best_thr = 0.0
    best_acc = -1.0
    for i in range(len(ss) - 1):
        if ss[i] == ss[i + 1]:
            continue
        thr = (ss[i] + ss[i + 1]) / 2.0
        acc = acc_at(X, y, w, thr)
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_thr = thr
    for thr in (ss[0] - 1.0, ss[-1] + 1.0, 0.0):
        acc = acc_at(X, y, w, thr)
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_thr = thr
    return best_thr


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = feats_np(X)
    p = F.shape[1]
    # tuning split: last 20% in file order
    nt = int(round(0.8 * n))
    if nt < 1:
        nt = n
    Ftr, Fvl = F[:nt], F[nt:]
    ytr, yvl = y[:nt], y[nt:]
    mu = Ftr.mean(axis=0)
    sd = Ftr.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)

    def standardize(A):
        return (A - mu) / sd

    Xtr_s = standardize(Ftr)
    Xvl_s = standardize(Fvl)
    n_pos = int((ytr == 1).sum())
    n_neg = nt - n_pos
    pos_weight = (n_neg / n_pos) if n_pos > 0 else 1.0
    best_lam = LAMBDA_GRID[0]
    best_acc = -1.0
    for lam in LAMBDA_GRID:
        w = train_logreg(Xtr_s, ytr, lam, pos_weight)
        acc = acc_at(Xvl_s, yvl, w, 0.0)
        if acc > best_acc + 1e-12:
            best_acc = acc
            best_lam = lam
    # retrain on all of train
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)

    def standardize_all(A):
        return (A - mu) / sd

    Xs = standardize_all(F)
    n_pos_all = int((y == 1).sum())
    n_neg_all = n - n_pos_all
    pos_weight_all = (n_neg_all / n_pos_all) if n_pos_all > 0 else 1.0
    w = train_logreg(Xs, y, best_lam, pos_weight_all)
    thr = choose_threshold(Xs, y, w)
    out = struct.pack("<3i", MAGIC, 1, p)
    out += mu.astype("<f8").tobytes()
    out += sd.astype("<f8").tobytes()
    out += w[:-1].astype("<f8").tobytes()
    out += struct.pack("<d", w[-1])
    out += struct.pack("<d", thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: time/frequency features + logistic regression.
 * ./infer weights.bin in.rec N  (d = 64, output one byte class index) */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define MAGIC 0x414E4F4D
#define D 64
#define P 20
#ifndef PI
#define PI 3.14159265358979323846
#endif

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); long sz = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(sz ? sz : 1);
    if (fread(b, 1, sz, f) != (size_t)sz) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static const unsigned char *next_rec(const unsigned char *buf, long n, long *pos, uint32_t *len) {
    if (*pos + 4 > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    uint32_t k = (uint32_t)buf[*pos] | ((uint32_t)buf[*pos + 1] << 8) |
                 ((uint32_t)buf[*pos + 2] << 16) | ((uint32_t)buf[*pos + 3] << 24);
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k;
    const unsigned char *r = buf + *pos + 4;
    *pos += 4 + (long)k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {(unsigned char)(k & 255), (unsigned char)((k >> 8) & 255),
                          (unsigned char)((k >> 16) & 255), (unsigned char)((k >> 24) & 255)};
    fwrite(h, 1, 4, f);
    fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0;
    long N = atol(argv[3]);
    unsigned char *wbuf = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = (int32_t)wbuf[0] | ((int32_t)wbuf[1] << 8) |
                    ((int32_t)wbuf[2] << 16) | ((int32_t)wbuf[3] << 24);
    int32_t version = (int32_t)wbuf[4] | ((int32_t)wbuf[5] << 8) |
                      ((int32_t)wbuf[6] << 16) | ((int32_t)wbuf[7] << 24);
    int32_t p = (int32_t)wbuf[8] | ((int32_t)wbuf[9] << 8) |
                ((int32_t)wbuf[10] << 16) | ((int32_t)wbuf[11] << 24);
    if (magic != MAGIC || version != 1 || p != P) { fprintf(stderr, "bad weights\n"); return 3; }
    long need = 12 + 3L * p * 8 + 8 + 8; /* mean + std + w, then b, then thr */
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *dbl = (const double *)(wbuf + 12);
    const double *mean = dbl;
    const double *stddev = dbl + p;
    const double *w = dbl + 2 * p;
    double b = dbl[2 * p];
    double thr = dbl[2 * p + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    long pos = 0;
    double v[D];
    double feat[P];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        for (int j = 0; j < D; j++) v[j] = (xi[j] / 255.0) * 8.0 - 4.0;
        double mean_v = 0;
        for (int j = 0; j < D; j++) mean_v += v[j];
        mean_v /= D;
        double var = 0;
        for (int j = 0; j < D; j++) { double dd = v[j] - mean_v; var += dd * dd; }
        var /= D;
        double std_v = sqrt(var);
        double max_dev = 0, min_v = v[0], max_v = v[0];
        for (int j = 0; j < D; j++) {
            double dd = fabs(v[j] - mean_v);
            if (dd > max_dev) max_dev = dd;
            if (v[j] < min_v) min_v = v[j];
            if (v[j] > max_v) max_v = v[j];
        }
        double range_v = max_v - min_v;
        double max_diff = 0, sum_abs_diff = 0;
        for (int j = 0; j < D - 1; j++) {
            double dd = fabs(v[j + 1] - v[j]);
            if (dd > max_diff) max_diff = dd;
            sum_abs_diff += dd;
        }
        double mean_abs_diff = sum_abs_diff / (D - 1);
        double mf = 0, ms = 0;
        for (int j = 0; j < 32; j++) mf += v[j];
        for (int j = 32; j < D; j++) ms += v[j];
        mf /= 32;
        ms /= 32;
        double level_shift = mf - ms;
        double acf_num = 0, acf_den = var * D;
        for (int j = 0; j < D - 1; j++) acf_num += (v[j] - mean_v) * (v[j + 1] - mean_v);
        double acf_lag1 = (acf_den > 0) ? acf_num / acf_den : 0.0;
        double E[8], total_E = 0;
        for (int m = 0; m < 8; m++) {
            double f = (m + 