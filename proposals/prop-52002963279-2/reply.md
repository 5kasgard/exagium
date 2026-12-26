```hypothesis
Family: label-statfeat — logistic regression over handcrafted anomaly statistics instead of raw per-byte tables.
The three anomaly types are exactly what simple window statistics expose: spikes dominate max |x - median|,
level shifts dominate half-window mean differences, and frequency changes dominate second-difference energy
and the residual after fitting a small bank of sinusoids. A 12-feature linear model on these should beat
label-linear (which must learn such invariants through one-hot byte tables) at similar or lower inference
cost (no 64x256 table walk; just sorts and a 3x3 fit on 64 doubles).
Features are computed identically in numpy (train) and C (infer) in double precision; training is IRLS with
ridge on the tuning-split-chosen feature set (fixed here), then all of train. Weights are 4 float arrays,
byte-exact reproducible (fixed seeds, no RNG used at all).
Falsification: if dev accuracy of the stat-feat model does not exceed the label-linear dev accuracy
(and its ns/item is not lower), the handcrafted statistics do not capture the injected anomalies and
the family should be dropped.
```

```python
"""label-statfeat: logistic regression on handcrafted anomaly window statistics.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single process)
Features per 64-byte window (bytes decoded as x = b*8/255 - 4):
 f0  max |x - median(x)|                      f1  mean of 3 largest |x - median|
 f2  |mean(first 32) - mean(last 32)|         f3  max |quarter mean - overall mean|
 f4  std of first differences                 f5  max |second difference|
 f6  min residual rms after fitting [1, cos, sin] at periods 64/32/16
 f7  std of x                                 f8  rms residual after linear detrend
 f9-f11 log1p of f0,f1,f2.
Standardized, logistic IRLS with ridge 1e-3 on the score for class 1 (class 0 = 1 - p).
Weights file: int32 magic 0x31544153, int32 F, then float32 mu[F], sd[F], w[F], b.
infer score = w . ((features - mu)/sd) + b; class 1 iff score > 0."""
import json, struct, sys

import numpy as np

FREQS = (1, 2, 4)
D = 64
LAM = 1e-3
MAGIC = 0x31544153


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n = X.shape[0]
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    med = np.median(x, axis=1, keepdims=True)
    r = np.sort(np.abs(x - med), axis=1)
    f0 = r[:, -1]
    f1 = r[:, -3:].mean(axis=1)
    mu = x.mean(axis=1)
    f2 = np.abs(x[:, :32].mean(axis=1) - x[:, 32:].mean(axis=1))
    q = x.reshape(n, 4, 16).mean(axis=2)
    f3 = np.abs(q - mu[:, None]).max(axis=1)
    d1 = np.diff(x, axis=1)
    f4 = d1.std(axis=1)
    d2 = np.diff(x, 2, axis=1)
    f5 = np.abs(d2).max(axis=1)
    t = np.arange(D, dtype=np.float64) / D
    best = np.full(n, np.inf)
    P = np.linalg.pinv(np.stack([np.ones(D), np.cos(2 * np.pi * FREQS[0] * t),
                                 np.sin(2 * np.pi * FREQS[0] * t)], axis=1))
    for k in FREQS:
        A = np.stack([np.ones(D), np.cos(2 * np.pi * k * t), np.sin(2 * np.pi * k * t)], axis=1)
        P = np.linalg.pinv(A)
        pred = (x @ P.T) @ A.T
        best = np.minimum(best, np.sqrt(((x - pred) ** 2).mean(axis=1)))
    f6 = best
    f7 = x.std(axis=1)
    tt = np.arange(D, dtype=np.float64)
    tt = (tt - tt.mean()) / tt.std()
    pred = (x * tt).sum(axis=1)[:, None] * tt / D  # slope * tt, intercept = mean absorbed in residual rms
    f8 = np.sqrt(((x - pred) ** 2).mean(axis=1))
    return np.stack([f0, np.log1p(f0), f1, np.log1p(f1), f2, np.log1p(f2),
                     f3, f4, f5, f6, f7, f8], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card (fixed 64-byte ordinal input; features are generic)
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd == 0.0, 1.0, sd)
    Z = (F - mu) / sd
    Z1 = np.concatenate([Z, np.ones((Z.shape[0], 1))], axis=1)
    w = np.zeros(Z1.shape[1])
    I = np.eye(Z1.shape[1]) * LAM
    I[-1, -1] = 0.0
    for _ in range(200):
        p = 1.0 / (1.0 + np.exp(-(Z1 @ w)))
        wt = np.clip(p * (1.0 - p), 1e-6, None)
        g = Z1.T @ (p - y) + I @ w
        Hm = (Z1 * wt[:, None]).T @ Z1 + I
        step = np.linalg.solve(Hm, g)
        w = w - step
        if np.max(np.abs(step)) < 1e-10:
            break
    wf, bf = w[:-1], w[-1]
    out = struct.pack("<ii", MAGIC, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += wf.astype("<f4").tobytes() + np.array([bf], "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Reads N 64-byte windows, computes the same statistics as train.py in double,
 * scores with stored logistic weights, writes N one-byte class records.
 * Weights: int32 magic 0x31544153, int32 F, float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64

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

static void isort(double *a, int n) {
    for (int i = 1; i < n; i++) {
        double v = a[i]; int j = i - 1;
        while (j >= 0 && a[j] > v) { a[j + 1] = a[j]; j--; }
        a[j + 1] = v;
    }
}

/* solve 3x3 system A u = c by Gaussian elimination with partial pivoting */
static void solve3(double A[3][3], double c[3], double u[3]) {
    for (int i = 0; i < 3; i++) {
        int p = i;
        for (int r = i + 1; r < 3; r++) if (fabs(A[r][i]) > fabs(A[p][i])) p = r;
        if (p != i) { for (int j = 0; j < 3; j++) { double t = A[i][j]; A[i][j] = A[p][j]; A[p][j] = t; }
                      double t = c[i]; c[i] = c[p]; c[p] = t; }
        for (int r = i + 1; r < 3; r++) {
            double m = A[r][i] / A[i][i];
            for (int j = i; j < 3; j++) A[r][j] -= m * A[i][j];
            c[r] -= m * c[i];
        }
    }
    for (int i = 2; i >= 0; i--) {
        double s = c[i];
        for (int j = i + 1; j < 3; j++) s -= A[i][j] * u[j];
        u[i] = s / A[i][i];
    }
}

/* residual rms after fitting [1, cos(2 pi k t/D), sin(2 pi k t/D)] by least squares */
static double sinfit_res(const double *x, int k) {
    double A[3][3] = {{0}}, c[3] = {0}, u[3];
    for (int i = 0; i < D; i++) {
        double t = (double)i / D, w = 2.0 * M_PI * k * t;
        double b[3] = {1.0, cos(w), sin(w)};
        for (int a = 0; a < 3; a++) {
            c[a] += b[a] * x[i];
            for (int bb = 0; bb < 3; bb++) A[a][bb] += b[a] * b[bb];
        }
    }
    solve3(A, c, u);
    double s = 0.0;
    for (int i = 0; i < D; i++) {
        double t = (double)i / D, w = 2.0 * M_PI * k * t;
        double pred = u[0] + u[1] * cos(w) + u[2] * sin(w);
        s += (x[i] - pred) * (x[i] - pred);
    }
    return sqrt(s / D);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (nw & 3)) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x31544153 || F < 1 || F > 256 ||
        nw != 8 + 16L * F) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *w = sd + F, *bp = w + F;
    unsigned char *xbuf = N ? slurp(argv[2], &nx) : NULL;
    double x[D], r[D], q[4], d1[D - 1], d2[D - 2], tt[D];
    for (int i = 0; i < D; i++) { tt[i] = ((double)i - 31.5) / sqrt(341.25); }
    for (long item = 0; item < N; item++) {
        uint32_t k; const unsigned char *rec = next_rec(xbuf, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", item, k, D); return 3; }
        double mean = 0.0;
        for (int i = 0; i < D; i++) { x[i] = rec[i] * (8.0 / 255.0) - 4.0; mean += x[i]; }
        mean /= D;
        for (int i = 0; i < D; i++) r[i] = fabs(x[i] - x[i]);
        /* median */
        double srt[D]; memcpy(srt, x, sizeof srt); isort(srt, D);
        double med = 0.5 * (srt[31] + srt[32]);
        for (int i = 0; i < D; i++) r[i] = fabs(x[i] - med);
        memcpy(srt, r, sizeof srt); isort(srt, D);
        double f0 = srt[D - 1];
        double f1 = (srt[D - 1] + srt[D - 2] + srt[D - 3]) / 3.0;
        double m1 = 0.0, m2 = 0.0;
        for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
        m1 /= 32.0; m2 /= 32.0;
        double f2 = fabs(m1 - m2);
        for (int t = 0; t < 4; t++) { q[t] = 0.0; for (int i = 0; i < 16; i++) q[t] += x[16 * t + i]; q[t] /= 16.0; }
        double f3 = 0.0;
        for (int t = 0; t < 4; t++) { double a = fabs(q[t] - mean); if (a > f3) f3 = a; }
        for (int i = 0; i < D - 1; i++) d1[i] = x[i + 1] - x[i];
        double dm = 0.0; for (int i = 0; i < D - 1; i++) dm += d1[i]; dm /= (D - 1);
        double v = 0.0; for (int i = 0; i < D - 1; i++) v += (d1[i] - dm) * (d1[i] - dm);
        double f4 = sqrt(v / (D - 1));
        for (int i = 0; i < D - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
        double f5 = 0.0;
        for (int i = 0; i < D - 2; i++) { double a = fabs(d2[i]); if (a > f5) f5 = a; }
        double f6 = sinfit_res(x, 1);
        double t6 = sinfit_res(x, 2); if (t6 < f6) f6 = t6;
        t6 = sinfit_res(x, 4); if (t6 < f6) f6 = t6;
        double xm = 0.0; for (int i = 0; i < D; i++) xm += x[i]; xm /= D;
        v = 0.0; for (int i = 0; i < D; i++) v += (x[i] - xm) * (x[i] - xm);
        double f7 = sqrt(v / D);
        double slope = 0.0;
        for (int i = 0; i < D; i++) slope += x[i] * tt[i];
        slope /= D;
        v = 0.0;
        for (int i = 0; i < D; i++) { double e = x[i] - slope * tt[i]; v += e * e; }
        double f8 = sqrt(v / D);
        double fv[256];
        fv[0] = f0; fv[1] = log1p(f0); fv[2] = f1; fv[3] = log1p(f1);
        fv[4] = f2; fv[5] = log1p(f2); fv[6] = f3; fv[7] = f4;
        fv[8] = f5; fv[9] = f6; fv[10] = f7; fv[11] = f8;
        double score = (double)*bp;
        for (int j = 0; j < F; j++) score += (double)w[j] * ((fv[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char cls = score > 0.0 ? 1 : 0;
        put_rec(stdout, &cls, 1);
    }
    return 0;
}
```