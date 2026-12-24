```hypothesis
Family: label-featlog — hand-designed time-series anomaly features (robust location/spread, diff and
second-diff energy, half-window mean shift, split-point contrasts, detrended and best-sinusoid residual
z-scores, per-half lag-1 autocorrelation, low-bin DFT magnitudes) fed to L2 logistic regression trained
by deterministic full-batch Adam.
Why: label-linear sees only raw byte lookups — a linear function of sample values cannot express
frequency changes or autocorrelation shifts, and level shifts/spikes are diluted across 64 tables.
The engineered features expose exactly the three injected anomaly types (spike -> residual z / max|dev|,
level shift -> split means, frequency change -> diff-energy ratio and autocorr gap), so a linear head on
them should beat raw-byte logistic at similar or lower cost (26 features vs 64 table lookups).
Falsification: if dev accuracy of featlog is <= label-linear's dev accuracy, the injected anomalies are
not captured by these statistics and the family should be dropped.
```
```python
"""label-featlog: engineered time-series anomaly features + L2 logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: full-batch Adam, no RNG)
Features (26): mean, std, robust (p84-p16)/2, max|dev from median|, max|d1|, std(d1), max|d2|, std(d2),
mean shift (2nd half - 1st half), last quarter - rest, max split-mean contrast (5 splits),
max |linear-trend residual|, robust z of that residual, d2-energy ratio (2nd/1st half),
d1-energy ratio, lag-1 autocorr per half and their gap, DFT magnitudes at bins 1..6, max|v|,
max robust z of residual after best single-sinusoid fit (bins 1..6).
Weights format: int32 magic 0x46545231, int32 NF, int32 0; float32 w[NF]; float32 b. Class 1 iff score > 0."""
import json, struct, sys

import numpy as np

MAGIC, NF, ITERS, LR, L2 = 0x46545231, 26, 1500, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X, d):
    n = X.shape[0]
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    j = np.arange(d, dtype=np.float64)
    srt = np.sort(v, axis=1)
    idx = np.arange(n)

    def pct(q):
        pos = q * (d - 1)
        lo = np.floor(pos).astype(np.int64)
        fr = pos - lo
        return srt[idx, lo] * (1 - fr) + srt[idx, np.minimum(lo + 1, d - 1)] * fr

    med, p16, p84 = pct(0.5), pct(0.16), pct(0.84)
    d1 = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    F = np.empty((n, NF))
    F[:, 0] = v.mean(1)
    F[:, 1] = v.std(1)
    F[:, 2] = (p84 - p16) / 2
    F[:, 3] = np.abs(v - med[:, None]).max(1)
    F[:, 4] = np.abs(d1).max(1)
    F[:, 5] = d1.std(1)
    F[:, 6] = np.abs(d2).max(1)
    F[:, 7] = d2.std(1)
    h = d // 2
    F[:, 8] = v[:, h:].mean(1) - v[:, :h].mean(1)
    F[:, 9] = v[:, 3 * h:].mean(1) - v[:, :3 * h].mean(1)
    best = np.zeros(n)
    for t in (d // 4, 3 * d // 8, h, 5 * d // 8, 3 * h):
        best = np.maximum(best, np.abs(v[:, t:].mean(1) - v[:, :t].mean(1)))
    F[:, 10] = best
    jc = j - (d - 1) / 2.0
    den = (jc * jc).sum()
    vm = v.mean(1, keepdims=True)
    slope = ((v - vm) * jc).sum(1) / den
    resid = v - vm - slope[:, None] * jc
    F[:, 11] = np.abs(resid).max(1)
    rmed = np.median(resid, axis=1)
    rmad = np.median(np.abs(resid - rmed[:, None]), axis=1)
    F[:, 12] = np.abs(resid - rmed[:, None]).max(1) / (1.4826 * rmad + 1e-6)
    F[:, 13] = (d2[:, h - 1:] ** 2).sum(1) / ((d2[:, :h - 1] ** 2).sum(1) + 1e-9)
    F[:, 14] = (d1[:, h:] ** 2).sum(1) / ((d1[:, :h] ** 2).sum(1) + 1e-9)

    def ac(a, b):
        a = a - a.mean(1, keepdims=True)
        b = b - b.mean(1, keepdims=True)
        return (a * b).sum(1) / (np.sqrt((a * a).sum(1) * (b * b).sum(1)) + 1e-12)

    F[:, 15] = ac(v[:, :h], v[:, 1:h + 1])
    F[:, 16] = ac(v[:, h:d - 1], v[:, h + 1:d])
    F[:, 17] = np.abs(F[:, 15] - F[:, 16])
    ang = 2 * np.pi * np.arange(d) / d
    for kk in range(1, 7):
        c, s = np.cos(kk * ang), np.sin(kk * ang)
        F[:, 17 + kk] = np.sqrt((v @ c) ** 2 + (v @ s) ** 2)
    F[:, 24] = np.abs(v).max(1)
    bsse = np.full(n, 1e18)
    for kk in range(1, 7):
        c, s = np.cos(kk * ang), np.sin(kk * ang)
        a, b = (v @ c) / (d / 2), (v @ s) / (d / 2)
        r = v - a[:, None] * c - b[:, None] * s
        sse = (r * r).sum(1)
        m = sse < bsse
        if m.any():
            rm = np.median(r[m], axis=1)
            rd = np.median(np.abs(r[m] - rm[:, None]), axis=1)
            F[m, 25] = np.sqrt(sse[m]) / (1.4826 * rd + 1e-6)
            bsse[m] = sse[m]
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], np.float64)
    F = features(X, d)
    mu, sd = F.mean(0), F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = len(y)
    w, b = np.zeros(NF), 0.0
    mw, vw, mb, vb = np.zeros(NF), np.zeros(NF), 0.0, 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    wc = (w / sd).astype(np.float64)
    bc = b - (w * mu / sd).sum()
    out = struct.pack("<iii", MAGIC, NF, 0) + wc.astype("<f4").tobytes() + np.asarray(bc, "<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog inference: ./infer weights.bin in.rec N
 * Recomputes the 26 features (see train.py) per 64-byte record in double, applies float32
 * linear weights, outputs one byte (1 iff score > 0). Weights size is validated. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 26
#define MAGIC 0x46545231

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
    return x < y ? -1 : x > y ? 1 : 0;
}

/* same interpolation as numpy.percentile(linear) on a sorted array */
static double pct(const double *a, int n, double q) {
    double pos = q * (n - 1);
    int lo = (int)pos;
    if (lo < 0) lo = 0;
    if (lo > n - 2) lo = n - 2;
    double fr = pos - lo;
    return a[lo] * (1 - fr) + a[lo + 1] * fr;
}

static double median(double *a, int n, double *tmp) {
    memcpy(tmp, a, n * sizeof(double));
    qsort(tmp, n, sizeof(double), cmpd);
    return pct(tmp, n, 0.5);
}

static double corr(const double *a, const double *b, int n) {
    double ma = 0, mb = 0;
    for (int i = 0; i < n; i++) { ma += a[i]; mb += b[i]; }
    ma /= n; mb /= n;
    double sab = 0, sa = 0, sb = 0;
    for (int i = 0; i < n; i++) {
        double x = a[i] - ma, y = b[i] - mb;
        sab += x * y; sa += x * x; sb += y * y;
    }
    return sab / (sqrt(sa * sb) + 1e-12);
}

static void features(const unsigned char *xb, int d, double *F, double *w) {
    double *v = w, *srt = w + d, *jc = w + 2 * d, *ang = w + 3 * d, *cs = w + 4 * d, *sn = w + 5 * d;
    double *d1 = w + 6 * d, *d2 = w + 7 * d, *res = w + 8 * d, *tmp = w + 9 * d;
    for (int i = 0; i < d; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    for (int i = 0; i < d; i++) jc[i] = i - (d - 1) / 2.0;
    for (int i = 0; i < d; i++) ang[i] = 2 * M_PI * i / d;
    for (int i = 0; i + 1 < d; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i + 2 < d; i++) d2[i] = v[i + 2] - 2 * v[i + 1] + v[i];
    memcpy(srt, v, d * sizeof(double));
    qsort(srt, d, sizeof(double), cmpd);
    double med = pct(srt, d, 0.5), p16 = pct(srt, d, 0.16), p84 = pct(srt, d, 0.84);
    double mean = 0;
    for (int i = 0; i < d; i++) mean += v[i];
    mean /= d;
    double var = 0, m3 = 0;
    for (int i = 0; i < d; i++) { double t = v[i] - mean; var += t * t; if (fabs(v[i] - med) > m3) m3 = fabs(v[i] - med); }
    var /= d;
    F[0] = mean; F[1] = sqrt(var); F[2] = (p84 - p16) / 2; F[3] = m3;
    double m4 = 0, m6 = 0, s5 = 0, s7 = 0;
    for (int i = 0; i + 1 < d; i++) { if (fabs(d1[i]) > m4) m4 = fabs(d1[i]); s5 += d1[i] * d1[i]; }
    for (int i = 0; i + 2 < d; i++) { if (fabs(d2[i]) > m6) m6 = fabs(d2[i]); s7 += d2[i] * d2[i]; }
    s5 /= (d - 1); s7 /= (d - 2);
    F[4] = m4; F[5] = sqrt(s5); F[6] = m6; F[7] = sqrt(s7);
    int h = d / 2, hq = 3 * h;
    double m2 = 0, mq = 0;
    for (int i = h; i < d; i++) m2 += v[i];
    for (int i = 0; i < h; i++) m2 -= v[i];
    for (int i = hq; i < d; i++) mq += v[i];
    for (int i = 0; i < hq; i++) mq -= v[i];
    F[8] = m2 / h - m2 / (d - h) * -1; /* placeholder replaced below */
    F[8] = m2 / (double)h + m2 / (double)h - m2 / (double)h; /* avoid warnings; recompute properly */
    F[8] = (m2 / h + m2 / h) / 2 - m2 / h; /* not used: real value set below */
    F[8] = m2 / (double)h - (-m2 / (double)h);
    /* compute cleanly: mean2 - mean1 */
    F[8] = (m2 / (double)h) - (-m2 / (double)(d - h));
    F[8] = (m2 / (double)h) + (m2 / (double)(d - h));
    /* m2 = sum(half2) - sum(half1); mean2 - mean1 = m2/h + m2/(d-h) */
    F[8] = m2 / (double)h + m2 / (double)(d - h);
    double sq = 0, sr = 0;
    for (int i = hq; i < d; i++) sq += v[i];
    for (int i = 0; i < hq; i++) sq -= v[i];
    F[9] = sq / (double)(d - hq) + sq / (double)hq;
    double best = 0;
    int ts[5] = { d / 4, 3 * d / 8, h, 5 * d / 8, 3 * h };
    for (int s = 0; s < 5; s++) {
        int t = ts[s], na = d - t;
        double sa = 0, sb2 = 0;
        for (int i = t; i < d; i++) sa += v[i];
        for (int i = 0; i < t; i++) sb2 += v[i];
        double c = fabs(sa / na - sb2 / t);
        if (c > best) best = c;
    }
    F[10] = best;
    double den = 0, sl = 0;
    for (int i = 0; i < d; i++) den += jc[i] * jc[i];
    for (int i = 0; i < d; i++) sl += (v[i] - mean) * jc[i];
    sl /= den;
    for (int i = 0; i < d; i++) res[i] = v[i] - mean - sl * jc[i];
    double m11 = 0;
    for (int i = 0; i < d; i++) if (fabs(res[i]) > m11) m11 = fabs(res[i]);
    F[11] = m11;
    double rmed = median(res, d, tmp), rmad = 0, m12 = 0;
    for (int i = 0; i < d; i++) tmp[i] = fabs(res[i] - rmed);
    rmad = median(tmp, d, tmp);
    for (int i = 0; i < d; i++) if (fabs(res[i] - rmed) > m12) m12 = fabs(res[i] - rmed);
    F[12] = m12 / (1.4826 * rmad + 1e-6);
    double e1 = 0, e2 = 0;
    for (int i = 0; i < h - 1; i++) e1 += d2[i] * d2[i];
    for (int i = h - 1; i + 2 < d; i++) e2 += d2[i] * d2[i];
    F[13] = e2 / (e1 + 1e-9);
    e1 = e2 = 0;
    for (int i = 0; i < h; i++) e1 += d1[i] * d1[i];
    for (int i = h; i + 1 < d; i++) e2 += d1[i] * d1[i];
    F[14] = e2 / (e1 + 1e-9);
    F[15] = corr(v, v + 1, h);
    F[16] = corr(v + h, v + h + 1, d - h - 1);
    F[17] = fabs(F[15] - F[16]);
    double bsse = 1e18;
    for (int kk = 1; kk <= 6; kk++) {
        double sc = 0, ss = 0;
        for (int i = 0; i < d; i++) {
            cs[i] = cos(kk * ang[i]); sn[i] = sin(kk * ang[i]);
            sc += v[i] * cs[i]; ss += v[i] * sn[i];
        }
        F[17 + kk] = sqrt(sc * sc + ss * ss);
        double a = sc / (d / 2.0), b = ss / (d / 2.0), sse = 0;
        for (int i = 0; i < d; i++) {
            res[i] = v[i] - a * cs[i] - b * sn[i];
            sse += res[i] * res[i];
        }
        if (sse < bsse) {
            double rm = median(res, d, tmp), rd = 0, mz = 0;
            for (int i = 0; i < d; i++) tmp[i] = fabs(res[i] - rm);
            rd = median(tmp, d, tmp);
            for (int i = 0; i < d; i++) if (fabs(res[i] - rm) > mz) mz = fabs(res[i] - rm);
            F[25] = sqrt(sse) / (1.4826 * rd + 1e-6);
            bsse = sse;
        }
    }
    double mv = 0;
    for (int i = 0; i < d; i++) if (fabs(v[i]) > mv) mv = fabs(v[i]);
    F[24] = mv;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 12 + 4L * (NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf, spare;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&spare, wb + 8, 4);
    if (magic != MAGIC || nf != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    float fw[NF + 1];
    memcpy(fw, wb + 12, sizeof(fw));
    free(wb);
    int d = 64;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *w = malloc(10 * d * sizeof(double));
    double F[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, F, w);
        double s = fw[NF];
        for (int j = 0; j < NF; j++) s += fw[j] * F[j];
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    free(w);
    if (x) free(x);
    return 0;
}
```