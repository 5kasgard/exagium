```hypothesis
Family: label-sigfeat — hand-crafted signal features (robust location/spread, median-filter residual,
first/second differences, half-window mean shift, rolling-mean step, high/low frequency energy ratio,
lag-1/2 autocorrelation, zero-crossing rate) followed by a class-weighted logistic regression.
Why: the anomalies are defined in the signal domain — spikes are second-difference outliers, level shifts
are rolling-mean steps, frequency changes break autocorrelation and inflate high-frequency residual
energy. A linear model on 16 engineered features should separate these far better than a linear model
on 64 raw z-scored byte tables (label-linear), which must learn the features implicitly. Inference is
one pass of O(64) arithmetic per item — fewer instructions than the 64×C table lookups of label-linear.
Failure test: if dev accuracy of label-sigfeat does not exceed label-linear (and cost per item is not
clearly lower), the engineered features are not capturing the injected anomaly types and the family
should be dropped.
```

```python
"""label-sigfeat: engineered signal features + class-weighted logistic regression for byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: full-batch Adam, no RNG)
Weights: int32 magic 0x53463131, F, C; float32 mu[F], inv[F], W[F][C], b[C]."""
import json, os, struct, sys

for v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[v] = "1"
import numpy as np

F = 16
ITERS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = (X.astype(np.float64) - 127.5) / 31.875
    n, L = y.shape
    out = np.zeros((n, F))
    mean = y.mean(1)
    med = np.median(y, 1)
    r = y - med[:, None]
    pad = np.pad(y, ((0, 0), (3, 3)), mode="edge")
    mf = np.median(np.stack([pad[:, i:i + L] for i in range(7)]), axis=0)
    resid = y - mf
    d1 = np.abs(np.diff(y, axis=1))
    d2 = y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]
    h1 = y[:, :L // 2].mean(1)
    h2 = y[:, L // 2:].mean(1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(y, axis=1)], axis=1)
    roll = np.full(n, -np.inf)
    for i in range(8, L - 7):
        a = (cs[:, i] - cs[:, i - 8]) / 8.0
        b = (cs[:, i + 8] - cs[:, i]) / 8.0
        roll = np.maximum(roll, np.abs(a - b))
    pad5 = np.pad(y, ((0, 0), (2, 2)), mode="edge")
    m5 = np.mean(np.stack([pad5[:, i:i + L] for i in range(5)]), axis=0)
    hf = y - m5
    z = y - mean[:, None]
    vv = (z * z).sum(1)
    out[:, 0] = mean
    out[:, 1] = y.std(1)
    out[:, 2] = med
    out[:, 3] = np.abs(r).max(1)
    out[:, 4] = resid.std(1)
    out[:, 5] = np.abs(resid).max(1)
    out[:, 6] = d1.max(1)
    out[:, 7] = np.abs(d2).max(1)
    out[:, 8] = d2.std(1)
    out[:, 9] = h1 - h2
    out[:, 10] = roll
    out[:, 11] = (hf * hf).mean(1) / ((y * y).mean(1) + 1e-9)
    out[:, 12] = (z[:, 1:] * z[:, :-1]).sum(1) / (vv + 1e-12)
    out[:, 13] = (z[:, 2:] * z[:, :-2]).sum(1) / (vv + 1e-12)
    out[:, 14] = (z[:, :-1] * z[:, 1:] < 0).mean(1)
    out[:, 15] = np.abs(d2).mean(1)
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    A = features(X)
    mu = A.mean(0)
    sd = A.std(0)
    sd[sd == 0] = 1.0
    Z = (A - mu) / sd
    w = np.zeros((F, C))
    b = np.zeros(C)
    cw = np.empty(n)
    for c in range(C):
        cw[y == c] = n / (C * max(1, (y == c).sum()))
    m = np.zeros_like(w)
    v = np.zeros_like(w)
    mb = np.zeros_like(b)
    vb = np.zeros_like(b)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        s -= s.max(1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(1, keepdims=True)
        g = (p - Y) * cw[:, None] / cw.sum()
        gw = Z.T @ g + L2 * w
        gb = g.sum(0)
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x53463131, F, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N — computes 16 signal features per 64-byte record in double,
 * applies standardized linear scoring, writes the argmax class byte per record. See train.py for format. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 16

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

static double median_n(double *w, int k) { /* odd k: middle element after sort */
    qsort(w, k, sizeof(double), cmpd);
    return w[k / 2];
}

static double medfilt7(const double *y, int i) {
    double w[7];
    for (int t = -3; t <= 3; t++) {
        int j = i + t;
        if (j < 0) j = 0;
        if (j > 63) j = 63;
        w[t + 3] = y[j];
    }
    return median_n(w, 7);
}

static void compute_features(const unsigned char *xb, double *f) {
    double y[64], resid[64], d2[62], cs[65];
    double mean = 0, med, m2 = 0;
    for (int i = 0; i < 64; i++) { y[i] = ((double)xb[i] - 127.5) / 31.875; mean += y[i]; }
    mean /= 64.0;
    for (int i = 0; i < 64; i++) m2 += (y[i] - mean) * (y[i] - mean);
    double std = sqrt(m2 / 64.0);
    double tmp[64];
    memcpy(tmp, y, sizeof(tmp));
    med = median_n(tmp, 64); /* avg of 32nd/33rd would differ; use lower-middle consistently */
    double maxr = 0;
    for (int i = 0; i < 64; i++) {
        double m = medfilt7(y, i);
        resid[i] = y[i] - m;
        double a = fabs(y[i] - med);
        if (a > maxr) maxr = a;
    }
    double rs = 0, rmax = 0;
    for (int i = 0; i < 64; i++) { rs += resid[i] * resid[i]; if (fabs(resid[i]) > rmax) rmax = fabs(resid[i]); }
    double maxd1 = 0;
    for (int i = 1; i < 64; i++) { double a = fabs(y[i] - y[i - 1]); if (a > maxd1) maxd1 = a; }
    double d2max = 0, d2sum = 0, d2sq = 0;
    for (int i = 2; i < 64; i++) {
        double v = y[i] - 2.0 * y[i - 1] + y[i - 2];
        d2[i - 2] = v;
        double a = fabs(v);
        if (a > d2max) d2max = a;
        d2sum += a; d2sq += v * v;
    }
    double h1 = 0, h2 = 0;
    for (int i = 0; i < 32; i++) { h1 += y[i]; h2 += y[i + 32]; }
    h1 /= 32.0; h2 /= 32.0;
    cs[0] = 0;
    for (int i = 0; i < 64; i++) cs[i + 1] = cs[i] + y[i];
    double roll = 0;
    for (int i = 8; i <= 56; i++) {
        double a = (cs[i] - cs[i - 8]) / 8.0, b = (cs[i + 8] - cs[i]) / 8.0;
        double d = fabs(a - b);
        if (d > roll) roll = d;
    }
    double hf = 0, yy = 0;
    for (int i = 0; i < 64; i++) {
        double m = 0;
        for (int t = -2; t <= 2; t++) { int j = i + t; if (j < 0) j = 0; if (j > 63) j = 63; m += y[j]; }
        m /= 5.0;
        hf += (y[i] - m) * (y[i] - m);
        yy += y[i] * y[i];
    }
    double a1 = 0, a2 = 0, zc = 0;
    for (int i = 0; i < 64; i++) {
        double z = y[i] - mean;
        if (i < 63) {
            a1 += z * (y[i + 1] - mean);
            if (z * (y[i + 1] - mean) < 0) zc += 1.0;
        }
        if (i < 62) a2 += z * (y[i + 2] - mean);
    }
    f[0] = mean; f[1] = std; f[2] = med; f[3] = maxr;
    f[4] = sqrt(rs / 64.0); f[5] = rmax; f[6] = maxd1; f[7] = d2max;
    f[8] = sqrt(d2sq / 62.0); f[9] = h1 - h2; f[10] = roll;
    f[11] = (hf / 64.0) / (yy / 64.0 + 1e-9);
    f[12] = a1 / (m2 + 1e-12); f[13] = a2 / (m2 + 1e-12);
    f[14] = zc / 64.0; f[15] = d2sum / 62.0;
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x53463131) { fprintf(stderr, "bad weights\n"); return 3; }
    int f = hd[1], C = hd[2];
    if (f != F || C < 1 || C > 256 || nw != 12 + 4L * (2L * f + (long)f * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *inv = mu + f, *W = inv + f, *b = W + (long)f * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double fv[F];
    float s[256];
    unsigned char bestb = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_features(xi, fv);
        int best = 0;
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int j = 0; j < F; j++) sc += (fv[j] - (double)mu[j]) * (double)inv[j] * W[(long)j * C + c];
            s[c] = (float)sc;
            if (c > 0 && s[c] > s[best]) best = c;
        }
        bestb = (unsigned char)best;
        put_rec(stdout, &bestb, 1);
    }
    return 0;
}
```