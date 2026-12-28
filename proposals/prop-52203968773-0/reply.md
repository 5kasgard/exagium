```hypothesis
Family: label-fex (hand-crafted time-series feature extractor + L2 logistic head, exported as plain float weights).
The three anomaly types (spike, +6sd level shift, frequency change) are each captured directly by cheap statistics:
max|deviation from a moving average| and max|residual from a linear fit| catch spikes, a split-mean statistic catches
level shifts, and diff statistics (mean|d1|, max|d2|, sign-change count, d1/d3 extrema) catch frequency changes.
17 standardized features scored by a 2-class logistic model costs ~1–3k instructions/item, well under featlog's
4433, while being far more task-aligned than raw-byte linear tables. Training is closed-form-style full-batch Adam
on 17 features: deterministic, seconds-long. If dev accuracy lands near the majority floor (0.895) or clearly below
label-linear (~0.96) while cost is similar, the feature set is wrong and the family fails.
```
```python
"""label-fex: hand-crafted anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (17, computed on the 64 raw bytes as floats): mean, std, range, mean|d1|, max|d1|, std d1,
mean|d2|, max|d2|, max|d3|, max split-mean difference (level shift), max|x-movavg5|, max|x-movavg9|,
least-squares slope, max|residual|, residual std, d1 sign changes, max|x-median|.
Weights: int32 magic 0x46455831, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, ITERS, L2 = 1, 0.05, 3000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    x = X.astype(np.float64)
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    tt = (tc * tc).sum()
    F = np.zeros((n, 17))
    for i in range(n):
        v = x[i]
        d1 = np.diff(v)
        d2 = np.diff(d1)
        d3 = np.diff(d2)
        s = np.sign(d1)
        signchg = int(np.sum(s[1:] * s[:-1] < 0))
        slope = (tc @ (v - v.mean())) / tt
        resid = v - (v.mean() + slope * tc)
        cs = np.cumsum(v)
        tot = cs[-1]
        ls = 0.0
        for j in range(8, d - 8):
            a = cs[j - 1] / j
            b = (tot - cs[j - 1]) / (d - j)
            e = abs(a - b)
            if e > ls:
                ls = e
        row = [v.mean(), v.std(), v.max() - v.min(),
               np.abs(d1).mean(), np.abs(d1).max(), d1.std(),
               np.abs(d2).mean(), np.abs(d2).max(), np.abs(d3).max(),
               ls]
        for w in (5, 9):
            h = w // 2
            m = 0.0
            for j in range(d):
                a = v[max(0, j - h):min(d, j + h + 1)].mean()
                e = abs(v[j] - a)
                if e > m:
                    m = e
            row.append(m)
        row += [slope, np.abs(resid).max(), resid.std(), float(signchg),
                np.abs(v - np.median(v)).max()]
        F[i] = row
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n, f = Z.shape
    rng = np.random.default_rng(SEED)
    w = np.zeros(f)
    b = 0.0
    m = np.zeros(f); v = np.zeros(f); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        m = 0.9 * m + 0.1 * gw
        v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    W = np.zeros((f, C))
    if C == 2:
        W[:, 1] = w
        W[:, 0] = -w
    else:
        W[:, 0] = w
    bb = np.zeros(C)
    if C == 2:
        bb[1] = b
        bb[0] = -b
    else:
        bb[0] = b
    out = struct.pack("<4i", 0x46455831, f, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + bb.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-fex: ./infer weights.bin in.rec N — computes 17 hand-crafted features per record and
 * scores them with a stored linear layer. Output: one byte per record, the argmax class.
 * Weights: int32 magic 0x46455831, F, C, 0; float32 mu[F], sd[F], W[F][C], b[C]. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

#define NF 17

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *xb, int d, double *F) {
    double x[512];
    if (d > 512) d = 512;
    for (int i = 0; i < d; i++) x[i] = (double)xb[i];
    double mean = 0, m2 = 0, mn = x[0], mx = x[0];
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) { m2 += (x[i] - mean) * (x[i] - mean); if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double sd = sqrt(m2 / d);
    double cs[512]; cs[0] = x[0];
    for (int i = 1; i < d; i++) cs[i] = cs[i - 1] + x[i];
    double d1[512], d2[512], d3[512];
    int n1 = d - 1, n2 = d - 2, n3 = d - 3;
    for (int i = 0; i < n1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < n2; i++) d2[i] = d1[i + 1] - d1[i];
    for (int i = 0; i < n3; i++) d3[i] = d2[i + 1] - d2[i];
    double a1 = 0, x1 = 0, s1 = 0, a2 = 0, x2 = 0, a3 = 0, x3 = 0, sgn = 0;
    for (int i = 0; i < n1; i++) { a1 += fabs(d1[i]); if (fabs(d1[i]) > x1) x1 = fabs(d1[i]); s1 += d1[i] * d1[i]; }
    for (int i = 0; i < n2; i++) { a2 += fabs(d2[i]); if (fabs(d2[i]) > x2) x2 = fabs(d2[i]); }
    for (int i = 0; i < n3; i++) { a3 += fabs(d3[i]); if (fabs(d3[i]) > x3) x3 = fabs(d3[i]); }
    for (int i = 0; i + 1 < n1; i++) if (d1[i] * d1[i + 1] < 0) sgn += 1.0;
    s1 = n1 > 0 ? sqrt(s1 / n1 - (a1 / n1) * (a1 / n1)) : 0.0;
    double ls = 0.0;
    for (int j = 8; j < d - 8; j++) {
        double a = cs[j - 1] / j, b = (cs[d - 1] - cs[j - 1]) / (d - j);
        double e = fabs(a - b);
        if (e > ls) ls = e;
    }
    double ma[2];
    for (int wi = 0; wi < 2; wi++) {
        int w = wi == 0 ? 5 : 9, h = w / 2, cnt;
        double m = 0.0, s;
        for (int j = 0; j < d; j++) {
            int lo = j - h < 0 ? 0 : j - h, hi = j + h + 1 > d ? d : j + h + 1;
            s = 0.0; cnt = hi - lo;
            for (int q = lo; q < hi; q++) s += x[q];
            double e = fabs(x[j] - s / cnt);
            if (e > m) m = e;
        }
        ma[wi] = m;
    }
    double tc = 0, tt = 0, vc = 0, vt = 0;
    for (int i = 0; i < d; i++) { tc += i; vc += x[i]; }
    tc = tc / d; vc = vc / d;
    for (int i = 0; i < d; i++) { double a = i - tc, b = x[i] - vc; tc -= 0; tt += a * a; vt += a * b; }
    double slope = vt / tt;
    double rmax = 0, rs = 0;
    for (int i = 0; i < d; i++) {
        double r = x[i] - (vc + slope * (i - tc));
        if (fabs(r) > rmax) rmax = fabs(r);
        rs += r * r;
    }
    double rsd = sqrt(rs / d);
    double med[512];
    memcpy(med, x, sizeof(double) * d);
    qsort(med, d, sizeof(double), cmpd);
    double medv = d % 2 ? med[d / 2] : 0.5 * (med[d / 2 - 1] + med[d / 2]);
    double dmed = 0;
    for (int i = 0; i < d; i++) { double e = fabs(x[i] - medv); if (e > dmed) dmed = e; }
    F[0] = mean; F[1] = sd; F[2] = mx - mn;
    F[3] = n1 ? a1 / n1 : 0; F[4] = x1; F[5] = s1;
    F[6] = n2 ? a2 / n2 : 0; F[7] = x2; F[8] = x3;
    F[9] = ls; F[10] = ma[0]; F[11] = ma[1];
    F[12] = slope; F[13] = rmax; F[14] = rsd;
    F[15] = sgn; F[16] = dmed;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46455831) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != NF || C < 1 || C > 256 || nw != 16 + 4L * (F + F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    float *mu = (float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], z[NF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        features(xi, (int)k, f);
        for (int j = 0; j < NF; j++) z[j] = (f[j] - (double)mu[j]) / (double)sd[j];
        for (int c = 0; c < C; c++) {
            double s = (double)b[c];
            for (int j = 0; j < NF; j++) s += z[j] * (double)W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```