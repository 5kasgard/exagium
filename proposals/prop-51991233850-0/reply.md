```hypothesis
Family: label-anostat — a handcrafted statistical-feature logistic regression for anomaly windows.
Idea: the three injected anomaly types (spike, level shift, frequency change) are each captured by cheap
window statistics: spike -> max deviation from median, big first/second differences, extreme-diff counts;
level shift -> half-window mean/std/mean-abs-dev asymmetry; frequency change -> zero-crossing-rate and
local-extrema-count asymmetry between halves. 16 features + standardized logistic regression.
Why well: prior record shows anomfeat (hand features) reached 0.9750 at 8789 instr/item and linear 0.9595
at 2394; combining the strongest anomaly-specific statistics with a linear head should beat label-linear's
accuracy at comparable or lower cost (~a few hundred instructions/item: two passes over 64 bytes, no tables).
Failure mode: if the quantized sinusoid nuisance variation dominates these statistics (frequency change of
the carrier mimicked by injected freq change), accuracy will plateau near the majority/linear floor; then
this family does not help.
```
```python
"""label-anostat: 16 handcrafted window statistics + logistic regression for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed on raw byte values (float64), standardized on train stats; logistic head trained by
full-batch Adam. Weights format: int32 magic 0x414E5331, int32 nf; float32 mu[nf], sd[nf], W[nf], b[1]."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E5331
SEED, STEPS, LR, L2 = 1, 3000, 0.08, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def extrema_counts(a):
    """count of local maxima + local minima, strict, per row"""
    c1 = (a[:, 1:-1] > a[:, :-2]) & (a[:, 1:-1] > a[:, 2:])
    c2 = (a[:, 1:-1] < a[:, :-2]) & (a[:, 1:-1] < a[:, 2:])
    return (c1 | c2).sum(axis=1).astype(np.float64)


def feats(X):
    x = X.astype(np.float64)
    n, d = x.shape
    h = d // 2
    med = np.median(x, axis=1)
    d1 = np.diff(x, axis=1)
    d2 = x[:, 2:] - x[:, :-2]
    a, b = x[:, :h], x[:, h:]
    da, db = d1[:, :h - 1], d1[:, h - 1:]
    zc = np.diff((x > med[:, None]).astype(np.int8), axis=1) != 0
    ad1 = np.abs(d1)
    F = np.stack([
        x.mean(1),
        x.std(1),
        ad1.max(1),
        ad1.mean(1),
        d1.std(1),
        np.abs(b.mean(1) - a.mean(1)),
        np.abs(b.std(1) - a.std(1)),
        np.abs(np.abs(b - med[:, None]).mean(1) - np.abs(a - med[:, None]).mean(1)),
        np.abs(x - med[:, None]).max(1),
        med - x.min(1),
        x.max(1) - med,
        np.abs(zc[:, :h - 1].sum(1) - zc[:, h - 1:].sum(1)).astype(np.float64),
        np.abs(extrema_counts(a) - extrema_counts(b)),
        np.abs(d2).max(1),
        (ad1 > (ad1.mean(1, keepdims=True) * 3.0 + 1.0)).sum(1).astype(np.float64),
        np.abs(d2).mean(1),
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    yy = (y == 1).astype(np.float64)
    W = np.zeros(nf)
    b = 0.0
    mW = np.zeros(nf); vW = np.zeros(nf); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ W + b)))
        g = p - yy
        gW = Z.T @ g / len(yy) + L2 * W
        gb = g.mean()
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", MAGIC, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + struct.pack("<d", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anostat: ./infer weights.bin in.rec N
 * Recomputes the 16 window statistics per record (must match train.py's feats()) and applies the
 * standardized logistic head. Output: one byte per record, 1 if p > 0.5. Weights format: see train.py.
 * Weights are double precision: int32 magic, int32 nf, float64 mu[nf], sd[nf], W[nf], b. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* median of n doubles; n even -> mean of the two middle values (matches numpy) */
static double median_of(double *tmp, const double *x, int n) {
    memcpy(tmp, x, sizeof(double) * n);
    qsort(tmp, n, sizeof(double), cmp_dbl);
    return n % 2 ? tmp[n / 2] : 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic; int32_t nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x414E5331 || nf < 1 || nf > 4096 || nw != 8L + 8L * (3L * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8);
    const double *sd = mu + nf;
    const double *W = sd + nf;
    double bias; memcpy(&bias, W + nf, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *F = malloc(sizeof(double) * nf);
    double *buf = malloc(sizeof(double) * 4096);
    unsigned char out1;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 8) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        int d = (int)k, h = d / 2;
        for (int j = 0; j < d; j++) buf[j] = (double)xi[j];
        /* pass 1: mean */
        double mean = 0.0, mn = buf[0], mx = buf[0];
        for (int j = 0; j < d; j++) { mean += buf[j]; if (buf[j] < mn) mn = buf[j]; if (buf[j] > mx) mx = buf[j]; }
        mean /= d;
        /* std (population, two-pass) */
        double vsum = 0.0;
        for (int j = 0; j < d; j++) { double e = buf[j] - mean; vsum += e * e; }
        double std = sqrt(vsum / d);
        double med = median_of(buf + d, buf, d); /* buf+d: need d spare doubles */
        /* diffs */
        double mad1a = 0, mad1b = 0, maxd1 = 0, sumd1a = 0, sumd1b = 0, v1 = 0, v2 = 0;
        double maxd2 = 0, sumd2 = 0, mada = 0, madb = 0;
        int n1 = h - 1, n2 = d - 1 - (h - 1);
        double thr;
        int cnt_big = 0;
        for (int j = 0; j + 1 < d; j++) {
            double dd = buf[j + 1] - buf[j], ad = fabs(dd);
            if (ad > maxd1) maxd1 = ad;
            if (j < n1) { mad1a += ad; sumd1a += dd; v1 += dd * dd; }
            else { mad1b += ad; sumd1b += dd; v2 += dd * dd; }
        }
        int nd1 = d - 1;
        thr = (mad1a + mad1b) / nd1 * 3.0 + 1.0;
        for (int j = 0; j + 1 < d; j++) if (fabs(buf[j + 1] - buf[j]) > thr) cnt_big++;
        mad1a /= n1; mad1b /= n2;
        double mean1 = 0, mean2 = 0;
        for (int j = 0; j < h; j++) { mean1 += buf[j]; mean2 += buf[h + j]; }
        mean1 /= h; mean2 /= d - h;
        double maa = 0, mab = 0;
        for (int j = 0; j < h; j++) { maa += fabs(buf[j] - med); mab += fabs(buf[h + j] - med); }
        maa /= h; mab /= d - h;
        double s1 = 0, s2 = 0;
        for (int j = 0; j < h; j++) { double e = buf[j] - mean1; s1 += e * e; e = buf[h + j] - mean2; s2 += e * e; }
        s1 = sqrt(s1 / h); s2 = sqrt(s2 / (d - h));
        for (int j = 0; j + 2 < d; j++) {
            double dd = fabs(buf[j + 2] - buf[j]);
            if (dd > maxd2) maxd2 = dd;
            sumd2 += dd;
        }
        int nd2 = d - 2;
        /* zero crossings of x - median per half */
        int zc1 = 0, zc2 = 0;
        for (int j = 0; j + 1 < d; j++) {
            int c = ((buf[j] > med) != (buf[j + 1] > med)) ? 1 : 0;
            if (j < h - 1) zc1 += c; else zc2 += c;
        }
        /* extrema counts per half */
        int e1 = 0, e2 = 0;
        for (int j = 1; j + 1 < h; j++)
            if ((buf[j] > buf[j - 1] && buf[j] > buf[j + 1]) || (buf[j] < buf[j - 1] && buf[j] < buf[j + 1])) e1++;
        for (int j = h + 1; j + 1 < d; j++)
            if ((buf[j] > buf[j - 1] && buf[j] > buf[j + 1]) || (buf[j] < buf[j - 1] && buf[j] < buf[j + 1])) e2++;
        /* assemble features in the same order as train.py */
        {
            int f = 0;
            F[f++] = mean;
            F[f++] = std;
            F[f++] = maxd1;
            F[f++] = (mad1a * n1 + mad1b * n2) / nd1;
            F[f++] = sqrt((v1 + v2) / nd1 - pow((sumd1a + sumd1b) / nd1, 2.0));
            F[f++] = fabs(mean2 - mean1);
            F[f++] = fabs(s2 - s1);
            F[f++] = fabs(mab - maa);
            /* max |x - med| */
            { double mres = 0; for (int j = 0; j < d; j++) { double r = fabs(buf[j] - med); if (r > mres) mres = r; } F[f++] = mres; }
            F[f++] = med - mn;
            F[f++] = mx - med;
            F[f++] = fabs((double)zc1 - zc2);
            F[f++] = fabs((double)e1 - e2);
            F[f++] = maxd2;
            F[f++] = (double)cnt_big;
            F[f++] = sumd2 / nd2;
            if (f != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        }
        (void)mada; (void)madb; (void)v1; (void)v2; (void)sumd1a; (void)sumd1b; (void)mad1a; (void)mad1b;
        double z = bias;
        for (int f = 0; f < nf; f++) z += W[f] * ((F[f] - mu[f]) / sd[f]);
        out1 = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```