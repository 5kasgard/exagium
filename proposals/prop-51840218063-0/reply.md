```hypothesis
Family: label-featlogit — engineered time-series features + L2 logistic regression with an
accuracy-tuned decision threshold, for the anomaly task. The three injected anomaly types
(spike, level shift, frequency change) are each captured by an explicit statistic: max curvature /
max second difference (spike), best-split mean and std shift (level shift), and sign-change counts
per half plus detrended residual structure (frequency change). A linear model on standardized
handcrafted features should separate these far better than a per-byte-table linear model
(label-linear), which must learn temporal structure implicitly, while inference is ~13 features of
O(d) work — much cheaper than table lookups over 64*W entries. Weights are trained full-batch
(momentum GD, deterministic, no RNG); the decision threshold is tuned on the last 20% of train.in
(file order) to maximize accuracy under the 10%-positive imbalance, then the model is refit on all
of train. Failure mode: if a nonlinearity or interactions between features are needed, dev
accuracy will not beat label-linear's; then this family should be dropped.
```

```python
"""label-featlogit: engineered time-series features + L2 logistic regression, threshold tuned
on the tuning split (last 20% of train.in, file order), then refit on all of train.
Deterministic full-batch momentum gradient descent, no RNG, single thread.
Weights format: int32 magic 0x31525446, d, F, C; float32 logit_tau, mu[F], sd[F], W[F][C], b[C].
"""
import json, math, struct, sys

import numpy as np

F_SEED_ITERS, LR, MOM, L2 = 15000, 0.5, 0.9, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X, dtype=np.float64)
    x = X * (8.0 / 255.0) - 4.0
    n, d = x.shape
    mean = x.mean(axis=1)
    std = x.std(axis=1)
    dx = np.diff(x, axis=1)
    f_mad = np.abs(dx).mean(axis=1)
    f_d2 = np.abs(np.diff(dx, axis=1)).max(axis=1)
    curv = 2.0 * x[:, 1:-1] - x[:, :-2] - x[:, 2:]
    f_cur = np.abs(curv).max(axis=1)
    csum = np.cumsum(x, axis=1)
    tot = csum[:, -1:]
    t = np.arange(1, d, dtype=np.float64)
    left = csum[:, :-1] / t
    right = (tot - csum[:, :-1]) / (d - t)
    f_split = np.abs(left - right).max(axis=1)
    h = d // 2
    f_stdsh = x[:, :h].std(axis=1) - x[:, h:].std(axis=1)
    signs = x > mean[:, None]
    sc1 = signs[:, :h].sum(axis=1).astype(np.float64)
    sc2 = signs[:, h:].sum(axis=1).astype(np.float64)
    f_sc1, f_sc2 = sc1, sc2
    f_scd = np.abs(sc1 - sc2)
    tt = np.arange(d, dtype=np.float64)
    tc = tt - tt.mean()
    denom = (tc * tc).sum()
    slope = ((x - mean[:, None]) * tc).sum(axis=1) / denom
    resid = x - mean[:, None] - slope[:, None] * tc
    f_rstd = resid.std(axis=1)
    f_maxdev = np.abs(x - mean[:, None]).max(axis=1)
    return np.stack([mean, std, f_mad, f_d2, f_cur, f_split, f_stdsh,
                     f_sc1, f_sc2, f_scd, slope, f_rstd, f_maxdev], axis=1)


def fit(Z, y, iters=F_SEED_ITERS):
    n, k = Z.shape
    cnt = np.bincount(y, minlength=2).astype(np.float64)
    w_samp = n / (2.0 * np.maximum(cnt[y], 1.0))
    W = np.zeros((k, 2))
    b = np.zeros(2)
    mW = np.zeros_like(W)
    mb = np.zeros_like(b)
    Y = np.eye(2)[y]
    sw = w_samp.sum()
    for _ in range(iters):
        s = Z @ W + b
        s -= s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) * w_samp[:, None] / sw
        gW = Z.T @ G + L2 * W
        gb = G.sum(axis=0)
        mW = MOM * mW - LR * gW
        mb = MOM * mb - LR * gb
        W += mW
        b += mb
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fd = feats(X)
    mu = Fd.mean(axis=0)
    sd = Fd.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Fd - mu) / sd
    ncut = int(len(y) * 4 // 5)
    W, b = fit(Z[:ncut], y[:ncut])
    p1 = 1.0 / (1.0 + np.exp(-(Z[:ncut] @ W + b)[:, 1]))
    best_tau, best_acc = 0.5, -1.0
    for tau in np.arange(0.02, 0.99, 0.01):
        acc = ((p1 >= tau).astype(np.int64) == y[:ncut]).mean()
        if acc > best_acc:
            best_acc, best_tau = acc, tau
    W, b = fit(Z, y)
    logit_tau = math.log(best_tau / (1.0 - best_tau))
    out = struct.pack("<4i", 0x31525446, d, Fd.shape[1], 2)
    out += struct.pack("<f", logit_tau)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlogit inference: ./infer weights.bin in.rec N
 * Recomputes the 13 engineered features per record in double, normalizes with stored
 * mean/std, scores with float32 logistic weights, applies tuned threshold on class 1. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 13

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

static void features(const unsigned char *b, int d, double *f) {
    double *x = malloc(sizeof(double) * d);
    double mean = 0.0;
    for (int i = 0; i < d; i++) { x[i] = b[i] * (8.0 / 255.0) - 4.0; mean += x[i]; }
    mean /= d;
    double var = 0.0, maxdev = 0.0;
    for (int i = 0; i < d; i++) {
        double dv = x[i] - mean; var += dv * dv;
        double ad = fabs(dv); if (ad > maxdev) maxdev = ad;
    }
    var /= d;
    double std = sqrt(var);
    double mad = 0.0, d2max = 0.0, curmax = 0.0;
    for (int i = 0; i + 1 < d; i++) mad += fabs(x[i + 1] - x[i]);
    mad /= (d - 1);
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(x[i + 2] - 2.0 * x[i + 1] + x[i]);
        if (a > d2max) d2max = a;
    }
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(2.0 * x[i + 1] - x[i] - x[i + 2]);
        if (a > curmax) curmax = a;
    }
    double tot = 0.0;
    for (int i = 0; i < d; i++) tot += x[i];
    double splitmax = 0.0, csum = 0.0;
    for (int t = 1; t < d; t++) {
        csum += x[t - 1];
        double lm = csum / t, rm = (tot - csum) / (d - t);
        double a = fabs(lm - rm);
        if (a > splitmax) splitmax = a;
    }
    int h = d / 2;
    double v1 = 0.0, v2 = 0.0;
    int sc1 = 0, sc2 = 0;
    for (int i = 0; i < h; i++) {
        double dv = x[i] - mean; v1 += dv * dv;
        if (x[i] > mean) sc1++;
    }
    for (int i = h; i < d; i++) {
        double dv = x[i] - mean; v2 += dv * dv;
        if (x[i] > mean) sc2++;
    }
    double stdsh = sqrt(v1 / h) - sqrt(v2 / (d - h));
    double tc = (d - 1.0) / 2.0, denom = 0.0, slope_num = 0.0;
    for (int i = 0; i < d; i++) { double c = i - tc; denom += c * c; }
    for (int i = 0; i < d; i++) slope_num += (x[i] - mean) * (i - tc);
    double slope = slope_num / denom;
    double rv = 0.0;
    for (int i = 0; i < d; i++) {
        double r = x[i] - mean - slope * (i - tc);
        rv += r * r;
    }
    double rstd = sqrt(rv / d);
    f[0] = mean; f[1] = std; f[2] = mad; f[3] = d2max; f[4] = curmax;
    f[5] = splitmax; f[6] = stdsh; f[7] = (double)sc1; f[8] = (double)sc2;
    f[9] = fabs((double)sc1 - (double)sc2); f[10] = slope; f[11] = rstd; f[12] = maxdev;
    free(x);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 20 || memcmp(wb, "FTR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t d, F, C;
    memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (F != NF || C != 2 || d < 8) { fprintf(stderr, "bad weights header\n"); return 3; }
    long nfloat = 1 + 2 * (long)F + (long)F * C + C;
    if (nw != 16 + 4L * nfloat) { fprintf(stderr, "bad weights size\n"); return 3; }
    float logit_tau; memcpy(&logit_tau, wb + 16, 4);
    const float *mu = (const float *)(wb + 20);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *bb = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    unsigned char out[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(r, d, f);
        double s0 = bb[0], s1 = bb[1];
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mu[j]) / (double)sd[j];
            s0 += z * (double)W[j * C + 0];
            s1 += z * (double)W[j * C + 1];
        }
        out[0] = (s1 >= (double)logit_tau) ? 1 : 0;
        put_rec(stdout, out, 1);
    }
    return 0;
}
```