```hypothesis
Family: label-spikefeat — a deterministic feature-space anomaly detector with a class-balanced logistic head.
Each 64-sample window is dequantized, then features are computed from a running-median(5) residual:
max|resid|, mean|resid|, fraction |resid|>2, std(resid), max|diff of median smooth|, first-vs-last-segment
mean shift, and global std. Injected spikes leave one huge median-residual outlier; level shifts leave a
sustained segment-level mean shift plus elevated residuals at the jump; frequency changes raise median-
residual energy broadly. A linear head on these robust features should separate the 10% positives far
better than raw-byte logistic regression (label-linear), which must learn sinusoid structure from scratch.
The only tuned setting (decision threshold) is chosen on the card's tuning split (last 20% of train.in,
file order); the head is then refit on all of train. Inference is O(d) per item — cheaper than label-linear's
d*W table lookups. Failure mode: if anomalies are not separable by these robust residual features, dev
accuracy will not beat the 0.895 majority floor-margin and this family should be dropped.
```

```python
"""label-spikefeat: robust median-residual features + class-balanced logistic head for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no randomness)
Weights file: magic "SPF1", int32 nf, float32 w[nf], b, thr, mu[nf], sd[nf].
The decision threshold is tuned on the tuning split (last 20% of train.in by file order) only; the head
is then refit on all of train with the chosen hyperparameters."""
import json, struct, sys

import numpy as np

ITERS, LR = 4000, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Y):
    """Y: float64 (n, d) dequantized windows -> (n, 7) float64 feature matrix."""
    n, d = Y.shape
    pad = np.pad(Y, ((0, 0), (2, 2)), mode="edge")
    med = np.empty((n, d))
    for i in range(d):
        med[:, i] = np.median(pad[:, i:i + 5], axis=1)
    r = Y - med
    h = max(1, d // 8)
    dm = np.abs(np.diff(med, axis=1))
    F = np.stack([
        np.abs(r).max(axis=1),
        np.abs(r).mean(axis=1),
        (np.abs(r) > 2.0).mean(axis=1),
        r.std(axis=1),
        dm.max(axis=1),
        np.abs(Y[:, -h:].mean(axis=1) - Y[:, :h].mean(axis=1)),
        Y.std(axis=1),
    ], axis=1)
    return F


def fit(F, y, mu, sd):
    """Class-balanced full-batch gradient descent on logistic loss. Deterministic."""
    Z = (F - mu) / sd
    n = len(y)
    X = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(X.shape[1])
    wpos = (n - y.sum()) / max(y.sum(), 1.0)
    sw = np.where(y == 1, wpos, 1.0)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-X @ w))
        g = X.T @ ((p - y) * sw) / n
        w -= LR * g
    return w[:-1], float(w[-1])


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = features(Y)
    n = len(y)
    cut = n - n // 5  # tuning split: last 20% by file order

    # tune the decision threshold on the tuning split only
    Ft, yt = F[cut:], y[cut:]
    mu_t, sd_t = Ft.mean(0), Ft.std(0); sd_t[sd_t == 0] = 1.0
    wt, bt = fit(Ft, yt, mu_t, sd_t)
    s = ((Ft - mu_t) / sd_t) @ wt + bt
    order = np.argsort(s, kind="stable")
    ss = s[order]
    cands = [(ss[0] - 1.0)]
    cands += [0.5 * (ss[i] + ss[i + 1]) for i in range(len(ss) - 1)]
    cands += [ss[-1] + 1.0]
    best_t, best_acc = 0.0, -1.0
    for t in cands:
        acc = (((s >= t).astype(np.float64)) == yt).mean()
        if acc > best_acc + 1e-15:
            best_acc, best_t = acc, t
    thr = best_t

    # refit on all of train
    mu, sd = F.mean(0), F.std(0); sd[sd == 0] = 1.0
    w, b = fit(F, y, mu, sd)
    nf = len(w)
    out = b"SPF1" + struct.pack("<i", nf)
    out += np.concatenate([w, [b, thr], mu, sd]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spikefeat inference: ./infer weights.bin in.rec N
 * Recomputes the train.py features per 64-sample window, standardizes with stored mu/sd,
 * scores with the stored logistic head, and compares against the stored threshold.
 * Weights format: "SPF1", int32 nf, float32 w[nf], b, thr, mu[nf], sd[nf]. */
#include <math.h>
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

static double median5(double *v) { /* insertion sort of 5, middle element */
    for (int i = 1; i < 5; i++) { double key = v[i]; int j = i - 1;
        while (j >= 0 && v[j] > key) { v[j + 1] = v[j]; j--; } v[j + 1] = key; }
    return v[2];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || memcmp(wb, "SPF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 7 || nw != 8 + 4L * (3 * nf + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *W = (const float *)(wb + 8);
    const float *b = W + nf, *thr = b + 1, *mu = thr + 1, *sd = mu + nf;

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k;
        if (d < 5) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        double *Y = malloc(sizeof(double) * d);
        for (int j = 0; j < d; j++) Y[j] = (double)xi[j] / 255.0 * 8.0 - 4.0;
        double *med = malloc(sizeof(double) * d), *r = malloc(sizeof(double) * d);
        double win[5];
        for (int j = 0; j < d; j++) {
            int a = j - 2 > 0 ? j - 2 : 0, c = j + 2 < d - 1 ? j + 2 : d - 1;
            for (int t = 0; t < 5; t++) { int idx = a + t; if (idx > c) idx = c; win[t] = Y[idx]; }
            med[j] = median5(win);
        }
        double a0 = 0, a1 = 0, m0 = 0, m1 = 0, sabs = 0, smax = 0, cnt = 0, sr = 0, sr2 = 0;
        double sy = 0, sy2 = 0, dmax = 0, h = (double)d / 8.0; int hi = d / 8; if (hi < 1) hi = 1;
        for (int j = 0; j < d; j++) {
            r[j] = Y[j] - med[j];
            double ar = fabs(r[j]);
            sabs += ar; if (ar > smax) smax = ar; if (ar > 2.0) cnt += 1.0;
            sr += r[j]; sr2 += r[j] * r[j];
            sy += Y[j]; sy2 += Y[j] * Y[j];
            if (j < hi) { m0 += Y[j]; }
            if (j >= d - hi) { m1 += Y[j]; }
            if (j + 1 < d) { double dd = fabs(med[j + 1] - med[j]); if (dd > dmax) dmax = dd; }
        }
        double n_ = (double)d;
        double mean_r = sr / n_, std_r = sqrt(sr2 / n_ - mean_r * mean_r);
        double mean_y = sy / n_, std_y = sqrt(sy2 / n_ - mean_y * mean_y);
        double shift = fabs(m1 / h - m0 / h);
        double F[7] = {smax, sabs / n_, cnt / n_, std_r, dmax, shift, std_y};
        double z = (double)*b;
        for (int j = 0; j < nf; j++) {
            double s = sd[j] != 0.0f ? (double)sd[j] : 1.0;
            z += ((double)W[j]) * ((F[j] - (double)mu[j]) / s);
        }
        out1 = (unsigned char)(z >= (double)*thr ? 1 : 0);
        put_rec(stdout, &out1, 1);
        free(Y); free(med); free(r);
    }
    return 0;
}
```