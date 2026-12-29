```hypothesis
Family: label-feats — interpretable anomaly-feature logistic regression. Instead of learning per-byte tables, extract 12 physics-motivated features per 64-sample window (mean, sd, MAD, top-2 spike scores vs MAD, half-mean shift, max prefix-mass deviation, zero-crossing rates per half and overall, lag-1 autocorrelation difference between halves, kurtosis, max step). The three injected anomaly types (spike, level shift, frequency change) map directly onto these statistics, so a 13-parameter logistic model should generalize far better than a 64x256 linear table, matching or beating label-linear accuracy at ~50x fewer parameters and very low per-item cost (a few sorts of 64 doubles). Risk: if anomalies are only detectable through joint nonlinear patterns the hand features miss, this underperforms; if dev accuracy drops below label-linear's, the hypothesis is refuted.
```

```python
"""label-feats: hand-crafted anomaly features + L2 logistic regression (deterministic, no RNG).
python3 -s -P train.py card.json train.in train.key weights.bin
Features (double precision, x = (byte-127.5)/31.875):
  mean, sd, MAD, top-2 |x-med|/MAD, half-mean shift/sd, max |cumsum(x-mean)|/(8*sd),
  zc(first half)-zc(second half), zc(total), ac1(second)-ac1(first), kurtosis, max|diff|/sd.
Standardized, Adam full-batch logistic, threshold delta tuned on last 20% of train (file order),
then refit on all train and fold delta into the bias.
weights.bin: int32 magic 0x31544546, F, C=2, 0; then float64 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

F = 12
ITERS, LR, L2 = 3000, 0.1, 1e-3
MAGIC = 0x31544546


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = (X.astype(np.float64) - 127.5) / 31.875
    n, d = X.shape
    m = X.mean(axis=1)
    xc = X - m[:, None]
    sd = np.sqrt((xc ** 2).sum(axis=1) / d)
    srt = np.sort(X, axis=1)
    med = 0.5 * (srt[:, d // 2 - 1] + srt[:, d // 2])
    dev = np.abs(X - med[:, None])
    dsrt = np.sort(dev, axis=1)
    mad = 0.5 * (dsrt[:, d // 2 - 1] + dsrt[:, d // 2])
    top1 = dsrt[:, -1] / (mad + 1e-6)
    top2 = dsrt[:, -2] / (mad + 1e-6)
    h1, h2 = X[:, :32], X[:, 32:]
    shift = (h2.mean(axis=1) - h1.mean(axis=1)) / (sd + 1e-6)
    c = np.cumsum(xc, axis=1)
    pmax = np.abs(c).max(axis=1) / (8.0 * sd + 1e-6)
    sgn = X < 0.0
    zc1 = (sgn[:, :31] != sgn[:, 1:32]).sum(axis=1)
    zc2 = (sgn[:, 32:63] != sgn[:, 33:]).sum(axis=1)
    zct = (sgn[:, :-1] != sgn[:, 1:]).sum(axis=1)

    def ac1(v):
        mv = v.mean(axis=1, keepdims=True)
        num = ((v[:, :-1] - mv) * (v[:, 1:] - mv)).sum(axis=1)
        den = ((v - mv) ** 2).sum(axis=1)
        return num / (den + 1e-12)

    m4 = (xc ** 4).mean(axis=1)
    dmax = np.abs(np.diff(X, axis=1)).max(axis=1)
    return np.stack([m, sd, mad, top1, top2, shift, pmax,
                     (zc1 - zc2).astype(np.float64), zct.astype(np.float64),
                     ac1(h2) - ac1(h1), m4 / (sd ** 4 + 1e-6),
                     dmax / (sd + 1e-6)], axis=1)


def fit(Z, y, iters=ITERS):
    n, k = Z.shape
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    for t in range(1, iters + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    ntune = n // 5
    A, Z = X[:n - ntune], X[n - ntune:]
    ya, yt = y[:n - ntune], y[n - ntune:]
    Fa, Ft = feats(A), feats(Z)
    mu, sd = Fa.mean(0), Fa.std(0)
    sd[sd == 0] = 1.0
    Za, Zt = (Fa - mu) / sd, (Ft - mu) / sd
    w, b = fit(Za, ya)
    best_d, best_acc = 0.0, -1.0
    s = Zt @ w + b
    for delta in np.linspace(-3.0, 5.0, 81):
        acc = ((s + delta > 0).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_d = acc, float(delta)
    Fall, Zall = feats(X), None
    mu2, sd2 = Fall.mean(0), Fall.std(0)
    sd2[sd2 == 0] = 1.0
    Zall = (Fall - mu2) / sd2
    w2, b2 = fit(Zall, y)
    b2 += best_d
    out = struct.pack("<4i", MAGIC, F, card["classes"], 0)
    out += np.concatenate([mu2, sd2, w2, [b2]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feats: ./infer weights.bin in.rec N — 12 anomaly features + logistic, one byte output. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 12
#define MAGIC 0x31544546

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
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median(double *v, int n) {
    qsort(v, n, sizeof(double), cmpd);
    return (n & 1) ? v[n / 2] : 0.5 * (v[n / 2 - 1] + v[n / 2]);
}

static void features(const unsigned char *b, const double *mu, const double *isv, double *z) {
    double x[64], dev[64], s1[32], s2[32], c = 0, pmax = 0, dmax = 0, m4 = 0;
    double m = 0, m1 = 0, m2 = 0;
    int i, zc1 = 0, zc2 = 0, zct = 0;
    for (i = 0; i < 64; i++) { x[i] = ((double)b[i] - 127.5) / 31.875; m += x[i]; }
    m /= 64.0;
    for (i = 0; i < 32; i++) { m1 += x[i]; m2 += x[i + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    double var = 0;
    for (i = 0; i < 64; i++) { double t = x[i] - m; var += t * t; }
    double sd = sqrt(var / 64.0);
    for (i = 0; i < 64; i++) dev[i] = fabs(x[i] - m);
    double med = median(dev, 64); /* dev destroyed by sort */
    for (i = 0; i < 64; i++) dev[i] = fabs(x[i] - m);
    qsort(dev, 64, sizeof(double), cmpd);
    double mad = 0.5 * (dev[31] + dev[32]), top1 = dev[63], top2 = dev[62];
    double num1 = 0, den1 = 0, num2 = 0, den2 = 0;
    for (i = 0; i < 32; i++) { s1[i] = x[i]; s2[i] = x[i + 32]; }
    for (i = 0; i < 64; i++) {
        double t = x[i] - m;
        c += t; if (fabs(c) > pmax) pmax = fabs(c);
        m4 += t * t * t * t;
        if (i < 63) { double dd = fabs(x[i + 1] - x[i]); if (dd > dmax) dmax = dd; }
    }
    m4 /= 64.0;
    for (i = 0; i < 31; i++) {
        if ((x[i] < 0) != (x[i + 1] < 0)) zc1++;
        if ((x[i + 32] < 0) != (x[i + 33] < 0)) zc2++;
        if ((x[i] < 0) != (x[i + 1] < 0)) zct++;
    }
    if ((x[31] < 0) != (x[32] < 0)) zct++;
    double t;
    for (i = 0; i < 32; i++) {
        t = s1[i] - m1; num1 += (i < 31) ? t * (s1[i + 1] - m1) : 0; den1 += t * t;
        t = s2[i] - m2; num2 += (i < 31) ? t * (s2[i + 1] - m2) : 0; den2 += t * t;
    }
    double f[NF] = {
        m, sd, mad,
        top1 / (mad + 1e-6), top2 / (mad + 1e-6),
        (m2 - m1) / (sd + 1e-6),
        pmax / (8.0 * sd + 1e-6),
        (double)(zc1 - zc2), (double)zct,
        num2 / (den2 + 1e-12) - num1 / (den1 + 1e-12),
        m4 / (sd * sd * sd * sd + 1e-6),
        dmax / (sd + 1e-6)
    };
    for (i = 0; i < NF; i++) z[i] = (f[i] - mu[i]) * isv[i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C, pad;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4); memcpy(&pad, wb + 12, 4);
    if (magic != MAGIC || F != NF || C != 2 || nw != 16 + 8L * (3 * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *isv = mu + NF,
                 *w = isv + NF, *bp = w + NF;
    double isd[NF];
    for (int i = 0; i < NF; i++) isd[i] = 1.0 / (isv[i] != 0.0 ? isv[i] : 1.0);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out = 0;
    double z[NF], s = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, mu, isd, z);
        s = *bp;
        for (int j = 0; j < NF; j++) s += z[j] * w[j];
        out = (s > 0.0) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```