```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature detector with a linear scorer. Each 64-sample window
is dequantized, a single sinusoid is fit by least squares over a frequency grid (1..10 cycles/window), and
9 features are extracted: mean, std, max/rms residual from the full fit, half-fit residual excess (catches
mid-window frequency change), max first difference and first/second-half mean gap (spike/level shift), and
residual half-mean gap and max second difference. A logistic model is trained on z-scored features, then the
decision threshold is picked on train to maximize accuracy (adapts to the 10% positive rate, unlike fixed
0.5). Injected spikes/shifts/frequency changes are near-deterministic given these features, so a linear rule
on them should beat a learned table model (label-linear) that must discover them from raw bytes, at ~50x
lower cost per item (no 64x256 table lookups). Failure mode: if generation noise/swing makes features
non-separable, accuracy would sit at/below the majority floor (~89.5%) — that result would refute it.
```

```python
"""label-anofeat: sinusoid-fit anomaly features + thresholded linear scorer.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG use)
Features (after dequantization x = b*8/255 - 4): fit y ~ a*sin + b*cos by LS over freq grid k=1..10
cycles/window (closed-form 2x2 normal equations, min SSE wins), take residual r.
 f0 mean(y)  f1 std(y)  f2 max|r|  f3 rms(r)  f4 rms(r_first_half)+rms(r_second_half)-rms(r)
 f5 max|diff(y)|  f6 |mean(y2)-mean(y1)|  f7 |mean(r2)-mean(r1)|  f8 max|2nd diff of r|
Z-score with train stats; logistic regression (Adam, full batch, L2 on weights only); decision threshold
t chosen on train to maximize accuracy (predict 1 iff w.z > t; ties resolved toward predicting 0).
Weights: int32 magic 0x31464E41, int32 nf, float32 mu[nf], sd[nf], w[nf], t."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31464E41
NFR = 10
NF = 9
EPOCHS, LR, L2 = 500, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def sinfit(y):
    n = y.shape[0]
    tt = np.arange(n, dtype=np.float64)
    beste, bestr = None, None
    for k in range(1, NFR + 1):
        w = 2.0 * np.pi * k / n
        c, s = np.cos(w * tt), np.sin(w * tt)
        Scc, Sss, Scs = c @ c, s @ s, c @ s
        det = Scc * Sss - Scs * Scs
        if abs(det) < 1e-12:
            continue
        a = (Sss * (c @ y) - Scs * (s @ y)) / det
        b = (Scc * (s @ y) - Scs * (c @ y)) / det
        r = y - a * c - b * s
        e = r @ r
        if beste is None or e < beste:
            beste, bestr = e, r
    return bestr if bestr is not None else y - y.mean()


def feats(X):
    n = X.shape[0]
    F = np.empty((n, NF), dtype=np.float64)
    for i in range(n):
        y = X[i].astype(np.float64) * 8.0 / 255.0 - 4.0
        r = sinfit(y)
        y1, y2 = y[:32], y[32:]
        r1, r2 = sinfit(y1), sinfit(y2)
        rms = math.sqrt((r @ r) / y.shape[0])
        F[i, 0] = y.mean()
        F[i, 1] = y.std()
        F[i, 2] = np.abs(r).max()
        F[i, 3] = rms
        F[i, 4] = math.sqrt((r1 @ r1) / 32) + math.sqrt((r2 @ r2) / 32) - rms
        F[i, 5] = np.abs(np.diff(y)).max()
        F[i, 6] = abs(y2.mean() - y1.mean())
        F[i, 7] = abs(r[32:].mean() - r[:32].mean())
        F[i, 8] = np.abs(r[2:] - 2.0 * r[1:-1] + r[:-2]).max()
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    w = np.zeros(NF, dtype=np.float64)
    b = 0.0
    mw = np.zeros(NF); vw = np.zeros(NF)
    mb = vb = 0.0
    for t in range(1, EPOCHS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (math.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    sc = Z @ w
    cand = np.sort(np.unique(sc))
    best_t, best_acc = cand[-1] + 1.0, float((y == 0).mean())
    for t in cand[::-1]:
        acc = float(((sc > t).astype(np.int64) == y).mean())
        if acc >= best_acc:
            best_acc, best_t = acc, t
    out = struct.pack("<ii", MAGIC, NF)
    out += np.concatenate([mu, sd, w, [best_t]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the 9 sinusoid-fit features per 64-byte record (double precision, same grid and normal
 * equations as train.py), z-scores with stored stats, and outputs 1 iff w.z > t else 0.
 * Weights: int32 magic 0x31464E41, int32 nf, then double mu[nf], sd[nf], w[nf], t. */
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

#define NFR 10
#define NF 9

static void sinfit(const double *y, int n, double *r) {
    double beste = 0.0; int have = 0;
    double tmp[NFR > 64 ? NFR : 64];
    for (int k = 1; k <= NFR; k++) {
        double w = 2.0 * M_PI * k / n;
        double Scc = 0, Sss = 0, Scs = 0, Scy = 0, Ssy = 0;
        for (int i = 0; i < n; i++) {
            double c = cos(w * i), s = sin(w * i);
            Scc += c * c; Sss += s * s; Scs += c * s;
            Scy += c * y[i]; Ssy += s * y[i];
        }
        double det = Scc * Sss - Scs * Scs;
        if (fabs(det) < 1e-12) continue;
        double a = (Sss * Scy - Scs * Ssy) / det;
        double b = (Scc * Ssy - Scs * Scy) / det;
        double e = 0;
        for (int i = 0; i < n; i++) {
            double c = cos(w * i), s = sin(w * i);
            tmp[i] = y[i] - a * c - b * s;
            e += tmp[i] * tmp[i];
        }
        if (!have || e < beste) { beste = e; memcpy(r, tmp, sizeof(double) * n); have = 1; }
    }
    if (!have) {
        double m = 0;
        for (int i = 0; i < n; i++) m += y[i];
        m /= n;
        for (int i = 0; i < n; i++) r[i] = y[i] - m;
    }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x4E || wb[2] != 0x46 || wb[3] != 0x31) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)(signed char)wb[7] << 24;
    if (nf != NF || nw != 8 + (long)nf * 8 * 3 + 8) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sd = mu + nf, *w = sd + nf;
    double thr = *(const double *)(w + nf);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[64], r[64], r1[32], r2[32], f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) y[j] = xi[j] * 8.0 / 255.0 - 4.0;
        sinfit(y, 64, r);
        double m1 = 0, m2 = 0;
        for (int j = 0; j < 32; j++) { m1 += y[j]; m2 += y[32 + j]; }
        m1 /= 32.0; m2 /= 32.0;
        double e1 = 0, e2 = 0, er = 0, ar = 0;
        for (int j = 0; j < 32; j++) { e1 += r[j] * r[j]; e2 += r[32 + j] * r[32 + j]; }
        sinfit(y, 32, r1); sinfit(y + 32, 32, r2);
        double q1 = 0, q2 = 0;
        for (int j = 0; j < 32; j++) { q1 += r1[j] * r1[j]; q2 += r2[j] * r2[j]; }
        double rms = sqrt(er / 64.0);
        double rmsfull = 0;
        for (int j = 0; j < 64; j++) { er += r[j] * r[j]; if (fabs(r[j]) > ar) ar = fabs(r[j]); }
        rmsfull = sqrt(er / 64.0);
        (void)e1; (void)e2;
        double dmax = 0, sdmax = 0, mr1 = 0, mr2 = 0;
        for (int j = 0; j < 63; j++) { double d = fabs(y[j + 1] - y[j]); if (d > dmax) dmax = d; }
        for (int j = 0; j < 32; j++) { mr1 += r[j]; mr2 += r[32 + j]; }
        mr1 /= 32.0; mr2 /= 32.0;
        for (int j = 0; j < 62; j++) {
            double d = fabs(r[j + 2] - 2.0 * r[j + 1] + r[j]);
            if (d > sdmax) sdmax = d;
        }
        double var = 0, mean = (m1 * 32.0 + m2 * 32.0) / 64.0;
        for (int j = 0; j < 64; j++) var += (y[j] - mean) * (y[j] - mean);
        var /= 64.0;
        f[0] = mean; f[1] = sqrt(var);
        f[2] = ar; f[3] = rmsfull;
        f[4] = sqrt(q1 / 32.0) + sqrt(q2 / 32.0) - rmsfull;
        f[5] = dmax; f[6] = fabs(m2 - m1);
        f[7] = fabs(mr2 - mr1); f[8] = sdmax;
        double s = 0;
        for (int j = 0; j < NF; j++) s += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = (s > thr) ? 1 : 0;
        unsigned char rec[1] = {out};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```