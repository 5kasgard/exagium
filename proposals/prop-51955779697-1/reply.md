```hypothesis
Family: label-anofeat — feature-engineered logistic regression for anomaly windows. Instead of learning per-byte table weights, train.py computes 16 interpreted statistics per 64-sample window (level, spread, amplitude, linear-trend slope, residual stats after detrending, first/second-difference extremes, zero-crossing count, half-window mean/std/zero-crossing asymmetry, lag-1 autocorrelation), z-scores them, and fits a class-balanced L2 logistic model with deterministic full-batch Adam. Spike anomalies show up as max |residual| and max |second difference|; level shifts as half-window mean differences; frequency changes as half-window zero-crossing differences — so a linear model on these features should separate the 10% anomalous class far better than the per-byte label-linear table, while inference is O(64) flops per item (similar or cheaper than the 64×256 table lookups). Risks: if the injected anomalies are not captured by these statistics, or the byte quantization destroys them, dev accuracy will be at or below label-linear's; then this family should be dropped.
```

```python
"""label-anofeat: feature-engineered balanced logistic regression for 64-sample anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (per window, raw byte values 0..255): mean, std, max-min, linear-trend slope, residual std/max-mean-abs
after removing mean+trend, mean/max |first diff|, max/std second diff, zero crossings, |mean(h1)-mean(h2)|,
|std(h1)-std(h2)|, |zc(h1)-zc(h2)|, lag-1 autocorrelation. Z-scored; class-weighted L2 logistic, full-batch Adam.
Weights format: int32 magic 0x414E4F31, F, C(=2, stored but binary head used); float32 mu[F], sd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F31
ITERS, LR, L2, SEED = 4000, 0.05, 1e-3, 1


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
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    m = X.mean(1)
    sd = X.std(1) + 1e-9
    amp = X.max(1) - X.min(1)
    slope = (X * tc).sum(1) / (tc * tc).sum()
    resid = X - m[:, None] - slope[:, None] * tc
    rstd = resid.std(1) + 1e-9
    rmax = np.abs(resid).max(1)
    rmean = np.abs(resid).mean(1)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    meand1 = np.abs(d1).mean(1)
    maxd1 = np.abs(d1).max(1)
    maxd2 = np.abs(d2).max(1)
    stdd2 = d2.std(1)
    s = np.sign(X - m[:, None])
    zc = (np.diff(s, axis=1) != 0).sum(1).astype(np.float64)
    h = d // 2
    h1, h2 = X[:, :h], X[:, h:]
    dm = np.abs(h1.mean(1) - h2.mean(1))
    dsd = np.abs(h1.std(1) - h2.std(1))
    s1 = np.sign(h1 - h1.mean(1, keepdims=True))
    s2 = np.sign(h2 - h2.mean(1, keepdims=True))
    zc1 = (np.diff(s1, axis=1) != 0).sum(1).astype(np.float64)
    zc2 = (np.diff(s2, axis=1) != 0).sum(1).astype(np.float64)
    dzc = np.abs(zc1 - zc2)
    a, b = X[:, :-1], X[:, 1:]
    am = a.mean(1, keepdims=True)
    bm = b.mean(1, keepdims=True)
    ac = ((a - am) * (b - bm)).sum(1) / np.sqrt(((a - am) ** 2).sum(1) * ((b - bm) ** 2).sum(1) + 1e-9)
    return np.stack([m, sd, amp, slope, rstd, rmax, rmean, meand1, maxd1,
                     maxd2, stdd2, zc, dm, dsd, dzc, ac], axis=1)


def main():
    json.load(open(sys.argv[1]))  # card read for contract compliance
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    n1 = max(y.sum(), 1.0)
    n0 = max(n - y.sum(), 1.0)
    w0 = n / (2.0 * n0)
    w1 = n / (2.0 * n1)
    sw = np.where(y > 0.5, w1, w0)
    sw /= sw.mean()
    rng = np.random.default_rng(SEED)
    w = rng.normal(0.0, 0.01, F.shape[1])
    b = 0.0
    mw = np.zeros_like(w)
    vw = np.zeros_like(w)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - y) * sw
        gw = (Z.T @ g) / n + L2 * w
        gb = g.sum() / n
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    C = 2
    W = np.zeros((C, F.shape[1]), np.float32)
    bb = np.zeros(C, np.float32)
    W[1] = w
    bb[1] = b  # binary: class-1 head decides; argmax first-wins gives 0 on ties
    out = struct.pack("<3i", MAGIC, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat inference: ./infer weights.bin in.rec N
 * Recomputes the 16 window features (must match train.py exactly), z-scores with stored mu/sd,
 * scores the class heads, outputs argmax class (first max wins) as a 1-byte record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16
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

static double sgn(double v) { return v > 0 ? 1.0 : (v < 0 ? -1.0 : 0.0); }

static void zc_count(const double *y, int n, double mean, int *out) {
    int c = 0;
    for (int i = 0; i + 1 < n; i++)
        if (sgn(y[i] - mean) != sgn(y[i + 1] - mean)) c++;
    *out = c;
}

static void compute_features(const unsigned char *xb, int d, double *f) {
    double y[512], tc[512];
    if (d > 512) d = 512;
    for (int i = 0; i < d; i++) { y[i] = (double)xb[i]; tc[i] = (double)i; }
    double tm = (d - 1) / 2.0;
    for (int i = 0; i < d; i++) tc[i] -= tm;
    double m = 0, m2 = 0, mn = 1e18, mx = -1e18;
    for (int i = 0; i < d; i++) {
        m += y[i]; m2 += y[i] * y[i];
        if (y[i] < mn) mn = y[i];
        if (y[i] > mx) mx = y[i];
    }
    m /= d;
    double var = m2 / d - m * m;
    double sd = sqrt(var > 0 ? var : 0) + 1e-9;
    double tcn = 0, tcc = 0, xtc = 0;
    for (int i = 0; i < d; i++) { tcn += tc[i] * tc[i]; tcc += tc[i]; xtc += y[i] * tc[i]; }
    double slope = (xtc - m * tcc) / tcn;
    double rs2 = 0, ra = 0, rmax = 0;
    for (int i = 0; i < d; i++) {
        double r = y[i] - m - slope * tc[i];
        rs2 += r * r; ra += fabs(r);
        if (fabs(r) > rmax) rmax = fabs(r);
    }
    double rstd = sqrt(rs2 / d) + 1e-9, rmean = ra / d;
    double mad1 = 0, xd1 = 0, xd2 = 0, sd2s = 0;
    double d2v[512];
    int nd1 = d - 1, nd2 = d - 2;
    for (int i = 0; i < nd1; i++) {
        double v = fabs(y[i + 1] - y[i]);
        mad1 += v; if (v > xd1) xd1 = v;
    }
    mad1 /= nd1 ? nd1 : 1;
    for (int i = 0; i < nd2; i++) d2v[i] = y[i + 2] - 2 * y[i + 1] + y[i];
    double m2v = 0;
    for (int i = 0; i < nd2; i++) { double v = fabs(d2v[i]); if (v > xd2) xd2 = v; m2v += d2v[i]; }
    m2v /= nd2 ? nd2 : 1;
    for (int i = 0; i < nd2; i++) { double e = d2v[i] - m2v; sd2s += e * e; }
    double stdd2 = sqrt(sd2s / (nd2 ? nd2 : 1));
    int zc; zc_count(y, d, m, &zc);
    int h = d / 2, h2d = d - h;
    double m1 = 0, m2h = 0, s1 = 0, s2h = 0;
    for (int i = 0; i < h; i++) { m1 += y[i]; s1 += y[i] * y[i]; }
    for (int i = h; i < d; i++) { m2h += y[i]; s2h += y[i] * y[i]; }
    m1 /= h; m2h /= h2d;
    double v1 = s1 / h - m1 * m1, v2 = s2h / h2d - m2h * m2h;
    double dm = fabs(m1 - m2h);
    double dsd = fabs(sqrt(v1 > 0 ? v1 : 0) - sqrt(v2 > 0 ? v2 : 0));
    int z1, z2; zc_count(y, h, m1, &z1); zc_count(y + h, h2d, m2h, &z2);
    double dzc = fabs((double)z1 - (double)z2);
    double am = 0, bm = 0, cab = 0, aa = 0, bb = 0;
    int nd = d - 1;
    for (int i = 0; i < nd; i++) { am += y[i]; bm += y[i + 1]; }
    am /= nd; bm /= nd;
    for (int i = 0; i < nd; i++) {
        double a = y[i] - am, b = y[i + 1] - bm;
        cab += a * b; aa += a * a; bb += b * b;
    }
    double ac = cab / sqrt(aa * bb + 1e-9);
    f[0] = m; f[1] = sd; f[2] = mx - mn; f[3] = slope; f[4] = rstd; f[5] = rmax; f[6] = rmean;
    f[7] = mad1; f[8] = xd1; f[9] = xd2; f[10] = stdd2; f[11] = (double)zc;
    f[12] = dm; f[13] = dsd; f[14] = dzc; f[15] = ac;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != MAGIC) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t C = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != NF || C < 1 || C > 256 ||
        nw != 12L + 4L * (2 * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + F;
    const float *W = sd + F;
    const float *B = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != NF * 4 || k < 64) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        compute_features(xi, (int)k, f);
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int j = 0; j < F; j++)
                s += (double)W[(long)c * F + j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```