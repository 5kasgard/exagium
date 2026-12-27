```hypothesis
Family: "residstat" — a fixed nonlinear feature extractor over the 64-sample window (robust residual and change-point statistics: max/median |first and second differences|, spike sharpness, half-window mean/std/energy ratios, lag-1 autocorrelation difference, level-shift jump of a 4-tap moving average, outlier count, position of max jump) followed by a plain logistic regression. Unlike cnn/conv/resid (learned filters, high cost, fragile) this directly encodes the three injected anomaly types: spikes make a huge second difference vs its median, level shifts make one huge first difference / moving-average jump or a half-mean gap, frequency changes change half-window second-difference energy and lag-1 autocorrelation. It should beat label-linear (0.9595 @ 2394) because raw byte values are a poor substrate for these events, while costing about the same (a handful of passes over 64 bytes plus a 15-feature dot product). If on dev it does not reach at least label-linear accuracy at comparable cost, or the tuned threshold does not separate classes (AUC near 0.5), the family fails here.
```
```python
"""residstat: fixed robust change/spike statistics over a fixed-size byte window + logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: magic "AFR1", int32 nfeat, float32 w[nfeat], float32 bias (threshold folded in).
Class 1 iff sum(w_i * f_i) + bias > 0."""
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.5, 1e-3
NF = 15


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(V):
    n = V.shape[0]
    d = np.diff(V, axis=1)                      # (n,63)
    sd = np.diff(V, 2, axis=1)                  # (n,62)
    ad, asd = np.abs(d), np.abs(sd)
    f = []
    f.append(ad.max(1))
    f.append(ad.mean(1))
    f.append(asd.max(1) / (np.median(asd, 1) + 1e-9))
    part = np.partition(ad, -2, axis=1)
    f.append(part[:, -2])
    medv = np.median(V, 1)
    dv = np.abs(V - medv[:, None])
    f.append(dv.max(1))
    h = 32
    m1, m2 = V[:, :h].mean(1), V[:, h:].mean(1)
    s1, s2 = V[:, :h].std(1), V[:, h:].std(1)
    f.append(np.abs(m1 - m2))
    f.append(np.log((s2 + 1e-6) / (s1 + 1e-6)))
    e1 = (sd[:, :31] ** 2).mean(1)
    e2 = (sd[:, 31:] ** 2).mean(1)
    f.append(np.log((e2 + 1e-9) / (e1 + 1e-9)))

    def corr(A):
        a, b = A[:, :-1], A[:, 1:]
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)

    f.append(corr(V[:, :h]) - corr(V[:, h:]))
    cs = np.cumsum(V, axis=1)
    ma = cs[:, 3:].copy()
    ma[:, 1:] -= cs[:, :-4]
    ma /= 4.0
    f.append(np.abs(np.diff(ma, axis=1)).max(1))
    sdd = d.std(1) + 1e-9
    f.append((ad > 3 * sdd[:, None]).sum(1).astype(np.float64))
    f.append(V.max(1) - V.min(1))
    f.append(dv.mean(1))
    f.append(ad.argmax(1) / 63.0)
    return np.stack(f, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(V)
    n = F.shape[0]
    mu, sg = F.mean(0), F.std(0)
    sg[sg == 0] = 1.0
    Z = (F - mu) / sg
    w = np.zeros(NF)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * g
        b -= LR * gb
    # threshold tuned on the tuning split only: last 20% of train.in by file order
    t0 = n - n // 5
    sc = Z[t0:] @ w + b
    yt = y[t0:]
    best_t, best_a = 0.0, -1.0
    for t in np.arange(-3.0, 3.0001, 0.01):
        a = ((sc > t).astype(np.float64) == yt).mean()
        if a > best_a + 1e-12:
            best_a, best_t = a, t
    # fold standardization and threshold into raw-feature weights
    wr = w / sg
    br = b - (w * mu / sg).sum() - best_t
    out = struct.pack("<4si", b"AFR1", NF) + wr.astype("<f4").tobytes() + struct.pack("<f", br)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* residstat infer: ./infer weights.bin in.rec N
 * Recomputes the 15 fixed statistics (double precision) and applies a linear score.
 * Weights: magic "AFR1", int32 nfeat, float32 w[nfeat], float32 bias. Output record: 4-byte len 1 + class byte. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *a, int n) { /* sorts a in place */
    qsort(a, n, sizeof(double), cmpd);
    return n & 1 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void stats(const unsigned char *xb, double *f) {
    double v[64], d[63], sd[62], asd[62], ad[63], asv[64];
    for (int j = 0; j < 64; j++) v[j] = xb[j] * (8.0 / 255.0) - 4.0;
    for (int j = 0; j < 63; j++) { d[j] = v[j + 1] - v[j]; ad[j] = fabs(d[j]); }
    for (int j = 0; j < 62; j++) { sd[j] = d[j + 1] - d[j]; asd[j] = fabs(sd[j]); }
    /* f0: max |d|, f1: mean |d| */
    double mx = ad[0], sum = 0.0;
    for (int j = 0; j < 63; j++) { if (ad[j] > mx) mx = ad[j]; sum += ad[j]; }
    f[0] = mx; f[1] = sum / 63.0;
    /* f2: max|sd| / median|sd| */
    memcpy(asv, asd, sizeof(asd));
    double med = median(asv, 62);
    double msd = asd[0];
    for (int j = 0; j < 62; j++) if (asd[j] > msd) msd = asd[j];
    f[2] = msd / (med + 1e-9);
    /* f3: second largest |d| */
    double m1 = -1e30, m2 = -1e30;
    for (int j = 0; j < 63; j++) {
        if (ad[j] > m1) { m2 = m1; m1 = ad[j]; }
        else if (ad[j] > m2) m2 = ad[j];
    }
    f[3] = m2;
    /* median of v */
    memcpy(asv, v, sizeof(v));
    double mv = median(asv, 64);
    double dmax = 0.0, dsum = 0.0;
    for (int j = 0; j < 64; j++) { double a = fabs(v[j] - mv); if (a > dmax) dmax = a; dsum += a; }
    f[4] = dmax;              /* f4 */
    f[13] = dsum / 64.0;      /* f13 */
    /* half means/stds (population) */
    double s1 = 0, s2 = 0;
    for (int j = 0; j < 32; j++) { s1 += v[j]; s2 += v[j + 32]; }
    double mu1 = s1 / 32.0, mu2 = s2 / 32.0;
    f[5] = fabs(mu1 - mu2);
    double q1 = 0, q2 = 0;
    for (int j = 0; j < 32; j++) { q1 += (v[j] - mu1) * (v[j] - mu1); q2 += (v[j + 32] - mu2) * (v[j + 32] - mu2); }
    double sd1 = sqrt(q1 / 32.0), sd2 = sqrt(q2 / 32.0);
    f[6] = log((sd2 + 1e-6) / (sd1 + 1e-6));
    /* second-difference energy halves (31 each) */
    double e1 = 0, e2 = 0;
    for (int j = 0; j < 31; j++) { e1 += sd[j] * sd[j]; e2 += sd[j + 31] * sd[j + 31]; }
    e1 /= 31.0; e2 /= 31.0;
    f[7] = log((e2 + 1e-9) / (e1 + 1e-9));
    /* lag-1 autocorrelation per half (31 pairs) */
    double a1[31], b1[31], a2[31], b2[31], sa = 0, sb = 0;
    for (int j = 0; j < 31; j++) { a1[j] = v[j]; b1[j] = v[j + 1]; a2[j] = v[j + 32]; b2[j] = v[j + 33]; sa += a1[j] + a2[j]; sb += b1[j] + b2[j]; }
    double ma_ = sa / 62.0, mb_ = sb / 62.0;
    double n1 = 0, d1 = 0, n2 = 0, d2 = 0, num = 0;
    for (int j = 0; j < 31; j++) {
        double aa = a1[j] - ma_, bb = b1[j] - mb_;
        num += aa * bb; n1 += aa * aa; d1 += bb * bb;
        aa = a2[j] - ma_; bb = b2[j] - mb_;
        num += aa * bb; n2 += aa * aa; d2 += bb * bb;
    }
    double c1 = num / (sqrt(n1 * d1) + 1e-12); /* note: num accumulated over both halves */
    /* recompute cleanly per half */
    double num1 = 0, num2 = 0;
    for (int j = 0; j < 31; j++) {
        num1 += (a1[j] - ma_) * (b1[j] - mb_);
        num2 += (a2[j] - ma_) * (b2[j] - mb_);
    }
    (void)n1; (void)d1;
    c1 = num1 / (sqrt(((n1 > 0) ? n1 : 0) * ((d1 > 0) ? d1 : 0)) + 1e-12);
    double c2 = num2 / (sqrt(((n2 > 0) ? n2 : 0) * ((d2 > 0) ? d2 : 0)) + 1e-12);
    f[8] = c1 - c2;
    /* moving average of 4, max |diff| */
    double ma[61];
    double cs = 0;
    for (int j = 0; j < 64; j++) { cs += v[j]; if (j >= 4) cs -= v[j - 4]; if (j >= 3) ma[j - 3] = cs / 4.0; }
    double md = 0;
    for (int j = 0; j < 60; j++) { double a = fabs(ma[j + 1] - ma[j]); if (a > md) md = a; }
    f[9] = md;
    /* outlier count: |d| > 3*std(d) (population) */
    double dm = 0;
    for (int j = 0; j < 63; j++) dm += d[j];
    dm /= 63.0;
    double dv = 0;
    for (int j = 0; j < 63; j++) dv += (d[j] - dm) * (d[j] - dm);
    double sdd = sqrt(dv / 63.0) + 1e-9;
    int cnt = 0;
    for (int j = 0; j < 63; j++) if (ad[j] > 3 * sdd) cnt++;
    f[10] = (double)cnt;
    /* f11: range, f14: position of max |d| (first occurrence) */
    double lo = v[0], hi = v[0];
    for (int j = 1; j < 64; j++) { if (v[j] < lo) lo = v[j]; if (v[j] > hi) hi = v[j]; }
    f[11] = hi - lo;
    int pos = 0;
    for (int j = 0; j < 63; j++) if (ad[j] > ad[pos]) pos = j;
    f[14] = (double)pos / 63.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || memcmp(wb, "AFR1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != 15 || nw != 8 + 4L * (nf + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    float w[16];
    memcpy(w, wb + 8, sizeof(float) * (nf + 1));
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[15];
    unsigned char rec[5];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        stats(x + pos + 4, f);
        pos += 4 + k;
        double s = w[nf];
        for (int j = 0; j < nf; j++) s += w[j] * f[j];
        unsigned char cls = s > 0.0 ? 1 : 0;
        rec[0] = 1; rec[1] = 0; rec[2] = 0; rec[3] = 0; rec[4] = cls;
        fwrite(rec, 1, 5, stdout);
    }
    return 0;
}
```