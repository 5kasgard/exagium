```hypothesis
Family: feature-MLP (label-feat): hand-crafted time-series anomaly features (linear-fit residuals, top-2 residual magnitudes, local spike score x[t]-(x[t-1]+x[t+1])/2, first/second differences, half-window mean shift, sign-crossing asymmetry between window halves, range, median deviation), z-scored, fed to a small logistic model trained with class-weighted Adam.

Why it should do well: the three anomaly types (spike, level shift, frequency change) are each nearly linearly separable in a couple of these features, while raw-byte z-scores (label-linear) must learn them indirectly. A ~20-dim feature vector also slashes infer cost (20 flops/feature vs 64 table lookups × width).

Failure mode: if the held-back dev anomalies are shaped differently than the card describes (tasks/anomaly.py), or feature noise dominates, dev accuracy will be ≤ label-linear's; that result would show the hand-crafted features do not capture the injected anomalies and the family should be dropped.
```

```python
"""label-feat: hand-crafted anomaly features + class-weighted logistic model.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (computed on raw byte values as floats): mean, sd, linear-fit slope, residual sd, max/min
residual, top-2 |residual|, max/min first difference, sd of first diff, max |second diff|, max/min
local spike score x[t]-0.5(x[t-1]+x[t+1]), half-mean shifts (32/32 and 16/16), sign-crossing count,
|crossings 1st half - 2nd half|, range, max |x - median|.  Z-scored; Adam full-batch, class-weighted.
Weights: int32 magic 0x31464541, d, F, C; float32 mu[F], isd[F], W[C][F], b[C]."""
import json, struct, sys
import numpy as np

MAGIC, STEPS, LR, L2 = 0x31464541, 4000, 0.1, 1e-3
TT2 = 21840.0  # sum (i-31.5)^2 for i in 0..63


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    tt = np.arange(X.shape[1]) - (X.shape[1] - 1) / 2.0
    mean = X.mean(1)
    sd = X.std(1)
    slope = ((X - mean[:, None]) @ tt) / TT2
    r = X - mean[:, None] - slope[:, None] * tt
    rsd = r.std(1)
    maxr, minr = r.max(1), -r.min(1)
    ar = np.abs(r)
    part = np.partition(ar, -2, axis=1)
    top1, top2 = part[:, -1], part[:, -2]
    d1 = np.diff(X, 1, axis=1)
    maxd1, mind1, sd1 = d1.max(1), -d1.min(1), d1.std(1)
    d2 = np.diff(X, 2, axis=1)
    maxd2 = np.abs(d2).max(1)
    s = X[:, 1:-1] - 0.5 * (X[:, :-2] + X[:, 2:])
    maxs, mins = s.max(1), -s.min(1)
    h1 = X[:, 32:].mean(1) - X[:, :32].mean(1)
    h2 = X[:, 48:].mean(1) - X[:, :16].mean(1)
    cc = ((r[:, :-1] * r[:, 1:]) < 0).sum(1).astype(np.float64)
    c1 = ((r[:, :31] * r[:, 1:32]) < 0).sum(1).astype(np.float64)
    c2 = ((r[:, 32:-1] * r[:, 33:]) < 0).sum(1).astype(np.float64)
    rng = X.max(1) - X.min(1)
    med = np.median(X, 1)
    maxmed = np.abs(X - med[:, None]).max(1)
    return np.stack([mean, sd, slope, rsd, maxr, minr, top1, top2, maxd1, mind1,
                     sd1, maxd2, maxs, mins, h1, h2, cc, np.abs(c1 - c2),
                     rng, maxmed], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    isd = 1.0 / (F.std(0) + 1e-12)
    Z = (F - mu) * isd
    n = len(y)
    npo = max(1, int((y == 1).sum()))
    wp = float(np.sqrt((n - npo) / npo))
    w = np.where(y == 1, wp, 1.0)
    Y = np.eye(C)[y]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    b1c, b2c, eps = 0.9, 0.999, 1e-8
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = ((P - Y) * w[:, None]) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = b1c * mW + (1 - b1c) * gW; vW = b2c * vW + (1 - b2c) * gW * gW
        mb = b1c * mb + (1 - b1c) * gb; vb = b2c * vb + (1 - b2c) * gb * gb
        W -= LR * (mW / (1 - b1c ** t)) / (np.sqrt(vW / (1 - b2c ** t)) + eps)
        b -= LR * (mb / (1 - b1c ** t)) / (np.sqrt(vb / (1 - b2c ** t)) + eps)
    out = struct.pack("<4i", MAGIC, d, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-feat: ./infer weights.bin in.rec N — computes hand-crafted anomaly features per record,
 * z-scores them with stored mean/inv-sd, class scores = W*f + b, argmax (first max wins).
 * Weights: int32 magic 0x31464541, d, F, C; float32 mu[F], isd[F], W[C][F], b[C]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

#define NF 20

static void feats(const unsigned char *xi, int d, double *f) {
    double x[512], r[512], cp[512], d1[512], d2[512], sp[512];
    if (d < 4 || d > 500) { fprintf(stderr, "bad d\n"); exit(3); }
    for (int i = 0; i < d; i++) { x[i] = xi[i]; cp[i] = xi[i]; }
    double sum = 0; for (int i = 0; i < d; i++) sum += x[i];
    double mean = sum / d;
    double ss = 0; for (int i = 0; i < d; i++) { double v = x[i] - mean; ss += v * v; }
    double sd = sqrt(ss / d);
    double tt2 = (double)d * ((double)d * d - 1.0) / 12.0;
    double num = 0;
    for (int i = 0; i < d; i++) num += (x[i] - mean) * (i - (d - 1) / 2.0);
    double slope = num / tt2;
    double rs = 0, maxr = -1e300, minr = 1e300, t1 = 0, t2 = 0;
    for (int i = 0; i < d; i++) {
        r[i] = x[i] - mean - slope * (i - (d - 1) / 2.0);
        rs += r[i] * r[i];
        if (r[i] > maxr) maxr = r[i];
        if (r[i] < minr) minr = r[i];
        double a = fabs(r[i]);
        if (a > t1) { t2 = t1; t1 = a; } else if (a > t2) t2 = a;
    }
    double rsd = sqrt(rs / d);
    int nd1 = d - 1;
    double mxd1 = -1e300, mnd1 = 1e300, s1 = 0;
    for (int i = 0; i < nd1; i++) {
        d1[i] = x[i + 1] - x[i];
        if (d1[i] > mxd1) mxd1 = d1[i];
        if (d1[i] < mnd1) mnd1 = d1[i];
        s1 += d1[i];
    }
    double m1 = s1 / nd1, ss1 = 0;
    for (int i = 0; i < nd1; i++) { double v = d1[i] - m1; ss1 += v * v; }
    double sd1 = sqrt(ss1 / nd1);
    int nd2 = d - 2;
    double mxd2 = 0;
    for (int i = 0; i < nd2; i++) {
        d2[i] = d1[i + 1] - d1[i];
        double a = fabs(d2[i]);
        if (a > mxd2) mxd2 = a;
    }
    double mxs = -1e300, mns = 1e300;
    for (int i = 1; i < d - 1; i++) {
        sp[i] = x[i] - 0.5 * (x[i - 1] + x[i + 1]);
        if (sp[i] > mxs) mxs = sp[i];
        if (sp[i] < mns) mns = sp[i];
    }
    double sh = 0, sh2 = 0;
    for (int i = d / 2; i < d; i++) sh += x[i];
    for (int i = 0; i < d / 2; i++) sh2 += x[i];
    double h1 = sh / (d - d / 2) - sh2 / (d / 2);
    double s3 = 0, s4 = 0, s5 = 0, s6 = 0;
    for (int i = d - 16; i < d; i++) s3 += x[i];
    for (int i = 0; i < 16; i++) s4 += x[i];
    double h2 = s3 / 16.0 - s4 / 16.0;
    double cc = 0, c1 = 0, c2 = 0;
    for (int i = 0; i + 1 < d; i++) if (r[i] * r[i + 1] < 0) cc += 1;
    for (int i = 0; i + 1 < d / 2; i++) if (r[i] * r[i + 1] < 0) c1 += 1;
    for (int i = d / 2; i + 1 < d; i++) if (r[i] * r[i + 1] < 0) c2 += 1;
    double mx = -1e300, mn = 1e300;
    for (int i = 0; i < d; i++) { if (x[i] > mx) mx = x[i]; if (x[i] < mn) mn = x[i]; }
    qsort(cp, d, sizeof(double), cmpd);
    double med = (d % 2) ? cp[d / 2] : 0.5 * (cp[d / 2 - 1] + cp[d / 2]);
    double mxmed = 0;
    for (int i = 0; i < d; i++) { double a = fabs(x[i] - med); if (a > mxmed) mxmed = a; }
    f[0] = mean; f[1] = sd; f[2] = slope; f[3] = rsd; f[4] = maxr; f[5] = -minr;
    f[6] = t1; f[7] = t2; f[8] = mxd1; f[9] = -mnd1; f[10] = sd1; f[11] = mxd2;
    f[12] = mxs; f[13] = -mns; f[14] = h1; f[15] = h2; f[16] = cc;
    f[17] = fabs(c1 - c2); f[18] = mx - mn; f[19] = mxmed;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464541) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 4 || d > 500 || F < 1 || F > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *isd = mu + F;
    const float *W = isd + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF > 32 ? NF : 32];
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)c * F + j] * (f[j] - mu[j]) * isd[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```