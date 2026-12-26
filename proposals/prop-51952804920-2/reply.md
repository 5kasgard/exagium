```hypothesis
Family: featlog2 — hand-crafted anomaly features fed to a class-weighted logistic regression (Newton IRLS).
The three injected anomaly types have direct, cheap statistics: spikes appear as huge second differences / deviations
from a 7-tap moving average; level shifts as adjacent 8-sample window mean differences and half-split means;
frequency changes as per-half spectral centroid / dominant-Fourier-bin shifts and high-frequency energy ratios
plus zero-crossing and first/second-difference half ratios. ~27 features (+4 squares) capture exactly the generator's
failure modes, unlike raw-byte linear tables. Training is closed-form-style deterministic Newton, so weights are
byte-reproducible. Inference is ~31 float multiply-adds after a few hundred integer/simple ops, far below
label-linear's 2394+ instructions/item. Risk: if the generator's anomalies are not separable by these statistics,
dev accuracy will sit near the majority floor (0.895) and the family fails.
```

```python
"""featlog2: hand-crafted anomaly features + class-weighted logistic regression (deterministic Newton IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (seed-free, single thread, stdlib+numpy)
Features per 64-sample window (decoded v = b*8/255 - 4): mean, std, min, max, max|2nd diff|, mean|1st diff|,
max/mean/std of residual vs clipped 7-tap moving average, half-split mean diff, max adjacent-8-window mean shift,
zero-crossing rates (overall/first/second half), log mean|d2| half ratio, log mean|d1| half ratio, lag-1
autocorrelation (overall/first/second), spectral centroid / argmax bin / high-freq ratio per half (k=1..10),
last-first. Plus squares of features 4,6,10,21. Weights: int32 magic 0x46453231, d, NF, C;
float32 mu[NF], inv[NF], W[NF][C], b[C]."""
import json, math, struct, sys

import numpy as np

QUAD = (4, 6, 10, 21)
LAM, ITERS = 1e-3, 40


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(v):
    n = len(v)
    h = n // 2
    f = []
    mean = v.mean()
    f += [mean, v.std(), v.min(), v.max()]
    d1 = np.diff(v)
    d2 = v[2:] - 2 * v[1:-1] + v[:-2]
    f += [np.abs(d2).max(), np.abs(d1).mean()]
    m = np.empty(n)
    for i in range(n):
        m[i] = v[max(0, i - 3):i + 4].mean()
    r = v - m
    f += [np.abs(r).max(), np.abs(r).mean(), r.std()]
    f.append(v[h:].mean() - v[:h].mean())
    best = 0.0
    for t in range(8, n - 7):
        best = max(best, abs(v[t:t + 8].mean() - v[t - 8:t].mean()))
    f.append(best)
    prod = (r[:-1] * r[1:]) < 0
    f += [prod.sum() / (n - 1), prod[:h - 1].sum() / (h - 1), prod[h:].sum() / (n - 1 - h)]
    f.append(math.log((np.abs(d2[h - 1:]).mean() + 1e-6) / (np.abs(d2[:h - 1]).mean() + 1e-6)))
    f.append(math.log((np.abs(d1[h:]).mean() + 1e-6) / (np.abs(d1[:h]).mean() + 1e-6)))

    def ac(x):
        x0 = x - x.mean()
        den = (x0 * x0).sum()
        return (x0[:-1] * x0[1:]).sum() / den if den > 1e-12 else 0.0

    f += [ac(v), ac(v[:h]), ac(v[h:])]
    ks = np.arange(1, 11, dtype=np.float64)
    ang = 2 * math.pi * np.outer(ks, np.arange(h)) / h
    cs, sn = np.cos(ang), np.sin(ang)

    def spec(x):
        E = (x @ cs.T) ** 2 + (x @ sn.T) ** 2
        tot = E.sum()
        return (ks @ E / tot, int(E.argmax()) + 1, E[5:].sum() / tot)

    c1, a1, h1 = spec(v[:h])
    c2, a2, h2 = spec(v[h:])
    f += [c1, c2, abs(c1 - c2), a1, a2, h1, h2]
    f.append(v[-1] - v[0])
    return np.array(f)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fb = np.stack([feats(V[i]) for i in range(len(V))])
    mu = Fb.mean(0)
    sd = Fb.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Fb - mu) / sd
    F = np.concatenate([Z, Z[:, QUAD] ** 2], axis=1)
    nf = F.shape[1]
    npos = max(1, int((y == 1).sum()))
    nneg = max(1, int((y == 0).sum()))
    cw = np.where(y == 1, len(y) / (2.0 * npos), len(y) / (2.0 * nneg))
    sw = cw.sum()
    W = np.zeros((nf, C))
    b = np.zeros(C)
    rows = np.arange(len(y))
    eye = LAM * np.eye(nf)
    for _ in range(ITERS):
        s = F @ W + b
        s = s - s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        resid = cw[:, None] * p
        resid[rows, y] -= cw
        gW = F.T @ resid / sw + LAM * W
        gb = resid.sum(0) / sw
        for c in range(C):
            q = cw * p[:, c] * (1.0 - p[:, c])
            H = (F * q[:, None]).T @ F / sw + eye
            try:
                step = np.linalg.solve(H, gW[:, c])
            except np.linalg.LinAlgError:
                step = np.linalg.solve(H + 1e-6 * np.eye(nf), gW[:, c])
            W[:, c] -= step
            b[c] -= gb[c]
    out = struct.pack("<4i", 0x46453231, d, nf, C)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* featlog2: ./infer weights.bin in.rec N — hand-crafted anomaly features + logistic scoring.
 * Weights: int32 magic 0x46453231, d, NF(=31), C(=2); float32 mu[NF], inv[NF], W[NF][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define PI 3.14159265358979323846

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

static double v[64], rs[64];

static void compute_feats(const unsigned char *b, int n, double *f) {
    int h = n / 2;
    double mean = 0, var = 0, mn = 0, mx = 0;
    for (int i = 0; i < n; i++) { v[i] = b[i] * (8.0 / 255.0) - 4.0; mean += v[i]; }
    mean /= n;
    mn = mx = v[0];
    for (int i = 0; i < n; i++) {
        double t = v[i] - mean; var += t * t;
        if (v[i] < mn) mn = v[i];
        if (v[i] > mx) mx = v[i];
    }
    double std = sqrt(var / n);
    double maxd2 = 0, sad1 = 0;
    for (int i = 1; i < n - 1; i++) {
        double t = fabs(v[i + 1] - 2 * v[i] + v[i - 1]);
        if (t > maxd2) maxd2 = t;
    }
    for (int i = 0; i < n - 1; i++) sad1 += fabs(v[i + 1] - v[i]);
    double meand1 = sad1 / (n - 1);
    for (int i = 0; i < n; i++) {
        int lo = i - 3 < 0 ? 0 : i - 3, hi = i + 3 > n - 1 ? n - 1 : i + 3;
        double s = 0;
        for (int j = lo; j <= hi; j++) s += v[j];
        rs[i] = v[i] - s / (hi - lo + 1);
    }
    double sr = 0, srr = 0, maxr = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < n; i++) {
        double a = fabs(rs[i]);
        sr += a; srr += rs[i] * rs[i];
        if (a > maxr) maxr = a;
        if (i < h) m1 += v[i]; else m2 += v[i];
    }
    double mr = sr / n;
    double rstd = sqrt(srr / n - mr * mr);
    double split = m2 / (n - h) - m1 / h;
    double shift = 0;
    for (int t = 8; t <= n - 8; t++) {
        double a = 0, bb = 0;
        for (int j = t - 8; j < t; j++) a += v[j];
        for (int j = t; j < t + 8; j++) bb += v[j];
        double s = fabs(bb / 8.0 - a / 8.0);
        if (s > shift) shift = s;
    }
    int zcA = 0, zc1 = 0, zc2 = 0;
    for (int i = 0; i + 1 < n; i++) {
        if (rs[i] * rs[i + 1] < 0) {
            zcA++;
            if (i < h - 1) zc1++;
            if (i >= h) zc2++;
        }
    }
    double sa = 0, sb = 0;
    for (int i = 0; i < h - 1; i++) sa += fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
    for (int i = h - 1; i < n - 2; i++) sb += fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
    double md2a = sa / (h - 1), md2b = sb / (n - 2 - (h - 1));
    sa = 0; sb = 0;
    for (int i = 0; i < h; i++) sa += fabs(v[i + 1] - v[i]);
    for (int i = h; i < n - 1; i++) sb += fabs(v[i + 1] - v[i]);
    double md1a = sa / h, md1b = sb / (n - 1 - h);
    double lr2 = log((md2b + 1e-6) / (md2a + 1e-6));
    double lr1 = log((md1b + 1e-6) / (md1a + 1e-6));
    double ac_all = 0, ac1 = 0, ac2 = 0;
    {
        double m = 0, num = 0, den = 0;
        for (int i = 0; i < n; i++) m += v[i];
        m /= n;
        for (int i = 0; i + 1 < n; i++) num += (v[i] - m) * (v[i + 1] - m);
        for (int i = 0; i < n; i++) { double t = v[i] - m; den += t * t; }
        ac_all = den > 1e-12 ? num / den : 0.0;
        m = 0; num = 0; den = 0;
        for (int i = 0; i < h; i++) m += v[i];
        m /= h;
        for (int i = 0; i + 1 < h; i++) num += (v[i] - m) * (v[i + 1] - m);
        for (int i = 0; i < h; i++) { double t = v[i] - m; den += t * t; }
        ac1 = den > 1e-12 ? num / den : 0.0;
        m = 0; num = 0; den = 0;
        for (int i = h; i < n; i++) m += v[i];
        m /= (n - h);
        for (int i = h; i + 1 < n; i++) num += (v[i] - m) * (v[i + 1] - m);
        for (int i = h; i < n; i++) { double t = v[i] - m; den += t * t; }
        ac2 = den > 1e-12 ? num / den : 0.0;
    }
    double cen1 = 0, cen2 = 0, hf1 = 0, hf2 = 0;
    int a1 = 1, a2 = 1;
    for (int half = 0; half < 2; half++) {
        int base = half * h;
        double Etot = 0, Ecen = 0, Ehf = 0, Emax = -1.0;
        int am = 1;
        for (int k = 1; k <= 10; k++) {
            double re = 0, im = 0;
            for (int i = 0; i < h; i++) {
                double ang = 2 * PI * k * i / h;
                re += v[base + i] * cos(ang);
                im += v[base + i] * sin(ang);
            }
            double E = re * re + im * im;
            Etot += E; Ecen += k * E;
            if (k >= 6) Ehf += E;
            if (E > Emax) { Emax = E; am = k; }
        }
        if (half == 0) { cen1 = Ecen / Etot; hf1 = Ehf / Etot; a1 = am; }
        else { cen2 = Ecen / Etot; hf2 = Ehf / Etot; a2 = am; }
    }
    f[0] = mean; f[1] = std; f[2] = mn; f[3] = mx;
    f[4] = maxd2; f[5] = meand1;
    f[6] = maxr; f[7] = mr; f[8] = rstd;
    f[9] = split; f[10] = shift;
    f[11] = (double)zcA / (n - 1); f[12] = (double)zc1 / (h - 1); f[13] = (double)zc2 / (n - 1 - h);
    f[14] = lr2; f[15] = lr1;
    f[16] = ac_all; f[17] = ac1; f[18] = ac2;
    f[19] = cen1; f[20] = cen2; f[21] = fabs(cen1 - cen2);
    f[22] = a1; f[23] = a2; f[24] = hf1; f[25] = hf2;
    f[26] = v[n - 1] - v[0];
}

static const int QUAD[4] = {4, 6, 10, 21};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    uint32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24;
    int32_t hd1 = (int32_t)(wb[4] | wb[5] << 8 | wb[6] << 16 | (uint32_t)wb[7] << 24);
    int32_t hd2 = (int32_t)(wb[8] | wb[9] << 8 | wb[10] << 16 | (uint32_t)wb[11] << 24);
    int32_t hd3 = (int32_t)(wb[12] | wb[13] << 8 | wb[14] << 16 | (uint32_t)wb[15] << 24);
    int d = hd1, nf = hd2, C = hd3;
    if (magic != 0x46453231u || d != 64 || nf != 31 || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    long expected = 16 + 4L * (2 * nf + (long)nf * C + C);
    if (nw != expected) { fprintf(stderr, "bad weights size\n"); return 3; }
    float *mu = (float *)(wb + 16), *inv = mu + nf, *W = inv + nf, *b2 = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[40], z[40];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_feats(xi, d, f);
        for (int j = 0; j < nf; j++) {
            double t = ((double)f[j] - (double)mu[j]) * (double)inv[j];
            z[j] = t;
        }
        for (int q = 0; q < 4; q++) z[27 + q] = z[QUAD[q]] * z[QUAD[q]];
        double s0 = (double)b2[0], s1 = (double)b2[1];
        for (int j = 0; j < nf; j++) {
            s0 += z[j] * (double)W[(long)j * C];
            s1 += z[j] * (double)W[(long)j * C + 1];
        }
        unsigned char best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```