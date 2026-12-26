```hypothesis
Family: label-featlog — hand-crafted signal features + L2 logistic regression (new family; not in the list).
Anomaly types here are statistical, not positional: an injected spike is an outlier in robust z-space
(large max|z| relative to MAD, huge second difference vs its median), a level shift is a sustained mean
displacement (CUSUM, half-mean difference), a frequency change alters local dynamics (second-diff energy,
lag-1 autocorrelation, zero-crossing rate, diff-magnitude ratios). ~24 such scalars per window should
linearly separate the 10% positives far better than a per-byte linear table over raw bytes, which must
learn temporal structure from scratch. Train: standardized features, class-weighted logistic regression
with Adam, fully deterministic. Weights file is tiny (4*24 floats), so infer.c cost per item is a few
thousand float ops — far below label-linear's 64x256 table walk. Failure mode: if the sinusoid phase/
frequency varies so much per window that robust features overlap across classes, dev accuracy will be
at or below label-linear; then this family should be dropped.
```

```python
"""label-featlog: hand-crafted signal features + class-weighted L2 logistic regression for the
anomaly card (64-sample quantized sinusoids, 10% with spike / level shift / frequency change).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, stdlib+numpy)
weights.bin: int32 magic 0x414E4F31, d, NF, 0; float32 mu[NF], sd[NF], w[NF], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 4000
MAGIC = 0x414E4F31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    n, d = X.shape
    mu = X.mean(1)
    sd = X.std(1)
    med = np.median(X, 1)
    mad = np.median(np.abs(X - med[:, None]), 1)
    zs = (X - med[:, None]) / np.maximum(mad[:, None], 1e-6)
    az = np.abs(zs)
    sz = np.sort(az, 1)
    d1 = np.diff(X, 1)
    d2 = np.diff(d1, 1)
    ad1, ad2 = np.abs(d1), np.abs(d2)
    m1, m2 = ad1.mean(1), ad2.mean(1)
    s1 = d1.std(1)
    s2 = d2.std(2) if False else d2.std(1)
    med1 = np.median(ad1, 1)
    med2 = np.median(ad2, 1)
    sg = np.sign(X - mu[:, None])
    cross = (np.diff(sg, 1) != 0).sum(1)
    cum = np.cumsum(X - mu[:, None], 1)
    cusum = np.max(np.abs(cum), 1) / (np.maximum(sd, 1e-6) * math.sqrt(d))
    half = (X[:, d // 2:].mean(1) - X[:, :d // 2].mean(1)) / np.maximum(mad, 1e-6)
    zc = (X - mu[:, None]) / np.maximum(sd, 1e-6)[:, None]
    skew = (zc ** 3).mean(1)
    kurt = (zc ** 4).mean(1)
    rng = X.max(1) - X.min(1)
    lag1 = (zc[:, 1:] * zc[:, :-1]).mean(1)
    frac1 = (ad1 > 3 * np.maximum(s1, 1e-6)[:, None]).mean(1)
    cnt4 = (az > 4).sum(1)
    top3 = sz[:, -1] ** 2 + sz[:, -2] ** 2 + sz[:, -3] ** 2
    F = np.column_stack([
        mu, sd, X.min(1), X.max(1), med, mad,
        az.max(1), top3, cnt4,
        ad1.max(1), m1, ad2.max(1), m2,
        ad2.max(1) / np.maximum(mad, 1e-6),
        m2 / np.maximum(m1, 1e-6),
        cross, cusum, half, skew, kurt, rng,
        lag1, frac1,
        ad2.max(1) / np.maximum(med2, 1e-6),
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = features(X)
    fmu = F.mean(0)
    fsd = F.std(0)
    fsd[fsd < 1e-9] = 1.0
    Z = (F - fmu) / fsd
    npos = y.sum()
    cw = np.where(y > 0, 0.5 * n / max(npos, 1.0), 0.5 * n / max(n - npos, 1.0))
    cw /= cw.mean()
    w = np.zeros(Z.shape[1])
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        r = cw * (p - y)
        gw = Z.T @ r / cw.sum() + L2 * w
        gb = r.sum() / cw.sum()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    nf = Z.shape[1]
    out = struct.pack("<4i", MAGIC, X.shape[1], nf, 0)
    out += fmu.astype("<f4").tobytes() + fsd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the same 24 signal features per 64-byte window as train.py, standardizes with the
 * stored mu/sd, applies the logistic weights, writes one 1-byte record (class 0/1) per input. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 4096
#define NF 24
#define MAGIC 0x414E4F31

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}
static double med_of(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], nf = hd[2];
    if (d < 3 || d > MAXD || nf != NF || nw != 16 + 16L * nf) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(hd + 4), *fsd = fmu + nf, *w = fsd + nf;
    float bf; memcpy(&bf, w + nf, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *xs = malloc(d * sizeof(double));
    double *tmp = malloc(2 * d * sizeof(double));
    double *d1 = malloc((d - 1) * sizeof(double));
    double *d2 = malloc((d - 2) * sizeof(double));
    double f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xs[j] = x[pos + 4 + j];
        pos += 4 + k;
        double mu = 0, var = 0, mn = 1e300, mx = -1e300;
        for (int j = 0; j < d; j++) {
            mu += xs[j];
            if (xs[j] < mn) mn = xs[j];
            if (xs[j] > mx) mx = xs[j];
        }
        mu /= d;
        for (int j = 0; j < d; j++) { double e = xs[j] - mu; var += e * e; }
        double sd = sqrt(var / d);
        memcpy(tmp, xs, d * sizeof(double));
        double m = med_of(tmp, d);
        for (int j = 0; j < d; j++) tmp[j] = fabs(xs[j] - m);
        double mad = med_of(tmp, d);
        double maxz = 0, top1 = 0, top2 = 0, top3 = 0, cnt4 = 0;
        for (int j = 0; j < d; j++) {
            double z = fabs(xs[j] - m) / (mad > 1e-6 ? mad : 1e-6);
            if (z > maxz) maxz = z;
            if (z > top1) { top3 = top2; top2 = top1; top1 = z; }
            else if (z > top2) { top3 = top2; top2 = z; }
            else if (z > top3) top3 = z;
            if (z > 4) cnt4 += 1;
        }
        for (int j = 0; j + 1 < d; j++) d1[j] = xs[j + 1] - xs[j];
        for (int j = 0; j + 2 < d; j++) d2[j] = d1[j + 1] - d1[j];
        int n1 = d - 1, n2 = d - 2;
        double m1 = 0, s1v = 0, a1max = 0, m2 = 0, s2v = 0, a2max = 0;
        for (int j = 0; j < n1; j++) { m1 += fabs(d1[j]); if (fabs(d1[j]) > a1max) a1max = fabs(d1[j]); }
        m1 /= n1;
        for (int j = 0; j < n1; j++) { double e = d1[j] - (xs[0] - xs[0]); (void)e; }
        { double mean1 = 0; for (int j = 0; j < n1; j++) mean1 += d1[j]; mean1 /= n1;
          for (int j = 0; j < n1; j++) s1v += (d1[j] - mean1) * (d1[j] - mean1); s1v = sqrt(s1v / n1); }
        for (int j = 0; j < n2; j++) { m2 += fabs(d2[j]); if (fabs(d2[j]) > a2max) a2max = fabs(d2[j]); }
        m2 /= n2;
        { double mean2 = 0; for (int j = 0; j < n2; j++) mean2 += d2[j]; mean2 /= n2;
          for (int j = 0; j < n2; j++) s2v += (d2[j] - mean2) * (d2[j] - mean2); s2v = sqrt(s2v / n2); }
        memcpy(tmp, d1, n1 * sizeof(double));
        for (int j = 0; j < n1; j++) tmp[j] = fabs(tmp[j]);
        double med1 = med_of(tmp, n1);
        memcpy(tmp, d2, n2 * sizeof(double));
        for (int j = 0; j < n2; j++) tmp[j] = fabs(tmp[j]);
        double med2 = med_of(tmp, n2);
        int cross = 0;
        double cusum = 0, cs = 0, halfa = 0, halfb = 0, skew = 0, kurt = 0, lag1 = 0;
        double frac1 = 0;
        for (int j = 0; j < d; j++) {
            double e = xs[j] - mu;
            cs += e;
            if (fabs(cs) > cusum) cusum = fabs(cs);
            double zc = e / (sd > 1e-6 ? sd : 1e-6);
            skew += zc * zc * zc; kurt += zc * zc * zc * zc;
            if (j < d / 2) halfa += xs[j]; else halfb += xs[j];
            if (j + 1 < d) {
                lag1 += zc * (xs[j + 1] - mu) / (sd > 1e-6 ? sd : 1e-6);
                if ((xs[j] - mu) * (xs[j + 1] - mu) < 0) cross++;
            }
            if (j < n1 && fabs(d1[j]) > 3 * (s1v > 1e-6 ? s1v : 1e-6)) frac1 += 1;
        }
        lag1 /= (d - 1); frac1 /= n1;
        skew /= d; kurt /= d;
        f[0] = mu; f[1] = sd; f[2] = mn; f[3] = mx; f[4] = m; f[5] = mad;
        f[6] = maxz; f[7] = top1 * top1 + top2 * top2 + top3 * top3; f[8] = cnt4;
        f[9] = a1max; f[10] = m1; f[11] = a2max; f[12] = m2;
        f[13] = a2max / (mad > 1e-6 ? mad : 1e-6);
        f[14] = m2 / (m1 > 1e-6 ? m1 : 1e-6);
        f[15] = cross;
        f[16] = cusum / ((sd > 1e-6 ? sd : 1e-6) * sqrt((double)d));
        f[17] = (halfb - halfa) / (d - d / 2) / (mad > 1e-6 ? mad : 1e-6) -
                0; /* halfb - halfa normalized below */
        f[17] = ((halfb / (d - d / 2)) - (halfa / (d / 2))) / (mad > 1e-6 ? mad : 1e-6);
        f[18] = skew; f[19] = kurt; f[20] = mx - mn;
        f[21] = lag1; f[22] = frac1;
        f[23] = a2max / (med2 > 1e-6 ? med2 : 1e-6);
        double logit = b;
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - fmu[j]) / (fsd[j] > 1e-9f ? fsd[j] : 1e-9f);
            logit += w[j] * z;
        }
        unsigned char cls = logit > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&cls, 1, 1, stdout);
    }
    return 0;
}
```