```hypothesis
Family: feature-logit — a fixed nonlinear feature extractor + weighted logistic regression (Newton/IRLS), a new family (not table, tree, kNN, n-gram, WiSARD, or majority).
Why: label-linear sees only per-byte z-scores, i.e. an essentially linear function of the raw samples; the three injected anomaly types (spike, level shift, frequency change) are highly nonlinear, local statistics. Hand-built features — robust deviations from a median-of-5 smoother, residual stats after a linear trend fit, half/quarter mean shifts, per-band DFT amplitudes, and half-window high-frequency-energy differences — expose each anomaly type with one or two features, so a tiny 29-feature logistic model should classify them far better than a linear map on bytes, at a much lower per-item cost (~a few hundred flops, one pass, no d×256 tables).
Risk: if the injected anomalies are subtle relative to the natural sinusoid variation, the engineered features may not separate classes, and dev accuracy would land at or below the label-linear baseline; then the family does not help.
```

```python
"""feature-logit: fixed nonlinear time-series features + weighted logistic regression (Newton/IRLS).
For the anomaly task: 64-sample windows, 2 classes. Deterministic, no randomness, single thread.
python3 -s -P train.py card.json train.in train.key weights.bin
weights.bin: int32 magic 0x464C4131, int32 nfeat, float32 mu[nf], sd[nf], w[nf], b."""
import json, math, struct, sys

import numpy as np

NF = 29
LAM = 1e-3
ITERS = 15
MAGIC = 0x464C4131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = x.shape
    d1 = np.diff(x, axis=1)
    d2 = np.diff(x, 2, axis=1)
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    slope = ((x - x.mean(1, keepdims=True)) * tc).sum(1, keepdims=True) / (tc * tc).sum()
    resid = x - (x.mean(1, keepdims=True) + slope * tc)
    med = np.median(x, axis=1, keepdims=True)
    mad = np.median(np.abs(x - med), axis=1, keepdims=True)
    j = np.arange(d, dtype=np.float64)[:, None]
    ph = -2.0 * math.pi * j * np.arange(1, 9)[None, :] / d
    A = np.hypot(x @ np.cos(ph), x @ np.sin(ph)) * 2.0 / d
    pad = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1)
    mdev = np.abs(x - np.median(win, axis=2))
    hf1 = np.abs(d1[:, :31]).mean(1, keepdims=True)
    hf2 = np.abs(d1[:, 32:]).mean(1, keepdims=True)
    f = np.column_stack([
        x.mean(1), x.std(1), x.min(1), x.max(1), x.max(1) - x.min(1),
        np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(d2).mean(1), np.abs(d2).max(1),
        (slope * (d - 1))[:, 0], resid.std(1), np.abs(resid).max(1),
        (x[:, 32:].mean(1) - x[:, :32].mean(1)),
        (x[:, 48:].mean(1) - x[:, :16].mean(1)),
        np.abs(x[:, 48:].mean(1) - x[:, :16].mean(1)),
        A,
        mdev.max(1), mad[:, 0], np.abs(x - med).max(1),
        (np.abs(x - med) > 2.5 * (1.4826 * mad + 1e-9)).mean(1),
        (hf1 - hf2)[:, 0], np.abs(hf1 - hf2)[:, 0],
    ])
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = np.hstack([(F - mu) / sd, np.ones((len(F), 1))])
    n = len(F)
    n1 = y.sum()
    wp = (n - n1) / max(n1, 1.0)
    sw = np.where(y == 1, wp, 1.0)
    lam_vec = np.full(NF + 1, LAM)
    lam_vec[-1] = 0.0
    w = np.zeros(NF + 1)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w, -60, 60)))
        g = Z.T @ (sw * (p - y)) / n + lam_vec * w
        H = (Z * (sw * p * (1 - p))[:, None]).T @ Z / n + np.diag(lam_vec)
        w = w - np.linalg.solve(H + 1e-9 * np.eye(NF + 1), g)
    out = struct.pack("<ii", MAGIC, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + np.array([w[NF]], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* feature-logit inference: ./infer weights.bin in.rec N
 * Recomputes the same 29 features per 64-byte window and thresholds a weighted
 * logistic score. Weights format: see train.py. libc + libm only, C11. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 29
#define MAGIC 0x464C4131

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

static double med_even(const double *v, int n) {
    double tmp[D]; memcpy(tmp, v, sizeof(double) * n);
    qsort(tmp, n, sizeof(double), cmpd);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static double med5(const double *x, int i) {
    double w[5]; int m = 0;
    for (int j = i - 2; j <= i + 2; j++) {
        int jj = j < 0 ? 0 : j >= D ? D - 1 : j;
        w[m++] = x[jj];
    }
    for (int a = 1; a < 5; a++) { double v = w[a]; int b = a - 1;
        while (b >= 0 && w[b] > v) { w[b + 1] = w[b]; b--; } w[b + 1] = v; }
    return w[2];
}

static void features(const unsigned char *b, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, mn = x[0], mx = x[0];
    for (int i = 0; i < D; i++) { mean += x[i]; if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    mean /= D;
    double var = 0;
    for (int i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
    double std = sqrt(var / D);
    double d1[D - 1], d2[D - 2], sa1 = 0, sa2 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < D - 1; i++) { d1[i] = x[i + 1] - x[i]; sa1 += fabs(d1[i]); if (fabs(d1[i]) > m1) m1 = fabs(d1[i]); }
    for (int i = 0; i < D - 2; i++) { d2[i] = d1[i + 1] - d1[i]; sa2 += fabs(d2[i]); if (fabs(d2[i]) > m2) m2 = fabs(d2[i]); }
    double tc = 0, num = 0, den = 0;
    for (int i = 0; i < D; i++) { double t = i - (D - 1) / 2.0; tc += t; num += t * (x[i] - mean); den += t * t; }
    (void)tc;
    double slope = num / den, slope_int = mean - slope * (D - 1) / 2.0;
    double rvar = 0, rmax = 0;
    for (int i = 0; i < D; i++) {
        double r = x[i] - (slope_int + slope * i);
        rvar += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    double rstd = sqrt(rvar / D);
    double h1 = 0, h2 = 0, q1 = 0, q4 = 0;
    for (int i = 0; i < 32; i++) h1 += x[i]; h1 /= 32;
    for (int i = 32; i < 64; i++) h2 += x[i]; h2 /= 32;
    for (int i = 0; i < 16; i++) q1 += x[i]; q1 /= 16;
    for (int i = 48; i < 64; i++) q4 += x[i]; q4 /= 16;
    double A[8];
    for (int k = 1; k <= 8; k++) {
        double cs = 0, sn = 0;
        for (int i = 0; i < D; i++) {
            double ph = -2.0 * M_PI * k * i / D;
            cs += x[i] * cos(ph); sn += x[i] * sin(ph);
        }
        A[k - 1] = 2.0 * sqrt(cs * cs + sn * sn) / D;
    }
    double mdmax = 0;
    for (int i = 0; i < D; i++) { double dv = fabs(x[i] - med5(x, i)); if (dv > mdmax) mdmax = dv; }
    double med = med_even(x, D);
    double ad[D], madv = 0, amax = 0, cnt = 0;
    for (int i = 0; i < D; i++) {
        ad[i] = fabs(x[i] - med);
        if (ad[i] > amax) amax = ad[i];
        if (ad[i] > 2.5 * (1.4826 * (madv = 0, ad[i]) + 1e-9)) { /* placeholder, recomputed below */ }
    }
    madv = med_even(ad, D);
    for (int i = 0; i < D; i++) if (ad[i] > 2.5 * (1.4826 * madv + 1e-9)) cnt += 1.0;
    cnt /= D;
    double sa1h = 0, sa2h = 0;
    for (int i = 0; i < 31; i++) sa1h += fabs(d1[i]); sa1h /= 31;
    for (int i = 32; i < 63; i++) sa2h += fabs(d1[i]); sa2h /= 31;
    int o = 0;
    f[o++] = mean; f[o++] = std; f[o++] = mn; f[o++] = mx; f[o++] = mx - mn;
    f[o++] = sa1 / (D - 1); f[o++] = m1; f[o++] = sa2 / (D - 2); f[o++] = m2;
    f[o++] = slope * (D - 1); f[o++] = rstd; f[o++] = rmax;
    f[o++] = h2 - h1; f[o++] = q4 - q1; f[o++] = fabs(q4 - q1);
    for (int k = 0; k < 8; k++) f[o++] = A[k];
    f[o++] = mdmax; f[o++] = madv; f[o++] = amax; f[o++] = cnt;
    f[o++] = sa1h - sa2h; f[o++] = fabs(sa1h - sa2h);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (nf != NF || nw != 8 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bias = w[NF];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * (f[j] - mu[j]) / sd[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```