```hypothesis
Family: label-featlog — hand-crafted signal-shape features per window (max deviation from median for spikes, moving-median residual, best split-point mean gap for level shifts, max |1st/2nd difference|, diff std, first-half vs second-half zero-crossing-rate gap for frequency changes, linear-fit residual max/std, range), standardized, fed to a logistic regression trained full-batch in numpy. These features directly match the three injected anomaly types (spike, level shift, frequency change), so a linear separator on them should beat a per-byte table linear model, which must learn shape from raw bytes. Decision threshold is tuned on the card's tuning split (last 20% of train.in) and folded into the bias; weights are then retrained deterministically on all of train. Failure mode: if anomalies are not separable by these statistics (e.g. frequency changes invisible to zero-crossing rate), dev accuracy will fall to the majority floor (~0.895) and this family loses to label-linear.
```
```python
"""label-featlog: hand-crafted shape features + logistic regression for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (float64, computed identically in infer.c): max|x-median|, max|x-moving-median5|, best split-point
mean gap (s in d/8..7d/8), max|2nd diff|, std(1st diff), max|1st diff|, |zero-crossing-rate half1 - half2|,
max|linear-fit residual|, residual std, range. Standardized by train stats; threshold tuned on the tuning
split (last 20% of train.in, file order), folded into the bias, final fit on all of train.
Weights: int32 magic 0x46454531, F, C(=2), d; float32 mu[F], sd[F], w[F], b."""
import json, struct, sys
import numpy as np

SEED, ITERS, LR = 1, 4000, 0.5


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def moving_median(x, d):
    xp = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    return np.median(np.stack([xp[:, k:k + d] for k in range(5)]), axis=0)


def feats(X):
    X = np.atleast_2d(X)
    n, d = X.shape
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    F = np.zeros((n, 10))
    med = np.median(x, axis=1)
    F[:, 0] = np.abs(x - med[:, None]).max(1)
    F[:, 1] = np.abs(x - moving_median(x, d)).max(1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for s in range(d // 8, d - d // 8 + 1):
        gap = np.abs(cs[:, s - 1] / s - (tot - cs[:, s - 1]) / (d - s))
        best = np.maximum(best, gap)
    F[:, 2] = best
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    F[:, 3] = np.abs(d2).max(1)
    d1 = np.diff(x, axis=1)
    F[:, 4] = d1.std(1)
    F[:, 5] = np.abs(d1).max(1)
    h = d // 2
    zc = []
    for a, b in ((0, h), (h, d)):
        m = x[:, a:b].mean(1, keepdims=True)
        zc.append(np.sum(x[:, a:b - 1] * x[:, a + 1:b] < 0, axis=1) / (b - a - 1.0))
    F[:, 6] = np.abs(zc[0] - zc[1])
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    slope = ((x - x.mean(1, keepdims=True)) * tc).sum(1) / (tc * tc).sum()
    res = x - x.mean(1, keepdims=True) - slope[:, None] * tc
    F[:, 7] = np.abs(res).max(1)
    F[:, 8] = res.std(1)
    F[:, 9] = x.max(1) - x.min(1)
    return F


def fit(F, y, iters=ITERS, lr=LR):
    n, k = F.shape
    w = np.zeros(k)
    b = 0.0
    yf = y.astype(np.float64)
    for _ in range(iters):
        s = F @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - yf) / n
        w -= lr * (F.T @ g)
        b -= lr * g.sum()
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    ntun = n - n // 5  # tuning split = last 20%, file order
    F = feats(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w, b = fit(Z[:ntun], y[:ntun])
    # tune the decision threshold on the tuning split only
    s = Z[:ntun] @ w + b
    best_t, best_a = 0.0, -1.0
    for t in np.arange(-1.0, 1.001, 0.05):
        a = ((s > t).astype(np.int64) == y[:ntun]).mean()
        if a > best_a:
            best_a, best_t = a, float(t)
    b -= best_t  # fold threshold into bias
    w, b = fit(Z, y)  # final fit on all of train
    b -= best_t
    out = struct.pack("<4i", 0x46454531, F.shape[1], 2, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-featlog: ./infer weights.bin in.rec N
 * Recomputes the same shape features as train.py (float64), standardizes, applies a linear
 * score, outputs class 1 if score > 0 else 0, one byte per record.
 * Weights: int32 magic 0x46454531, F, C, d; float32 mu[F], sd[F], w[F], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define DMAX 512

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

static double median_of(double *a, int n) { /* sorts a in place */
    qsort(a, n, sizeof(double), cmpd);
    return n % 2 ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454531) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2], d = hd[3];
    if (F != 10 || C != 2 || d < 8 || d > DMAX || nw != 16 + 4L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *w = sd + F;
    float bias; memcpy(&bias, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xx[DMAX], tmp[DMAX], win[9], f[16];
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) xx[j] = xi[j] * 8.0 / 255.0 - 4.0;
        /* f0: max |x - median| */
        memcpy(tmp, xx, sizeof(double) * d);
        double med = median_of(tmp, d);
        double m0 = 0;
        for (int j = 0; j < d; j++) { double a = fabs(xx[j] - med); if (a > m0) m0 = a; }
        f[0] = m0;
        /* f1: max |x - moving median(5)| (clipped window) */
        double m1 = 0;
        for (int j = 0; j < d; j++) {
            int lo = j - 2 < 0 ? 0 : j - 2, hi = j + 2 > d - 1 ? d - 1 : j + 2, c = 0;
            for (int q = lo; q <= hi; q++) win[c++] = xx[q];
            double mm = median_of(win, c);
            double a = fabs(xx[j] - mm);
            if (a > m1) m1 = a;
        }
        f[1] = m1;
        /* f2: best split-point mean gap, s in [d/8, d-d/8] */
        double cs[DMAX], tot = 0, best = 0;
        for (int j = 0; j < d; j++) { tot += xx[j]; cs[j] = tot; }
        for (int s = d / 8; s <= d - d / 8; s++) {
            double gap = fabs(cs[s - 1] / s - (tot - cs[s - 1]) / (d - s));
            if (gap > best) best = gap;
        }
        f[2] = best;
        /* f3: max |second difference|; f4,f5: std / max |first difference| */
        double m2 = 0, s1 = 0, s2 = 0, m3 = 0;
        for (int j = 1; j + 1 < d; j++) {
            double a2 = fabs(xx[j + 1] - 2.0 * xx[j] + xx[j - 1]);
            if (a2 > m2) m2 = a2;
        }
        for (int j = 1; j < d; j++) {
            double a = xx[j] - xx[j - 1];
            s1 += a; s2 += a * a;
            if (fabs(a) > m3) m3 = fabs(a);
        }
        int nd = d - 1;
        double mean1 = s1 / nd;
        f[3] = m2;
        f[4] = sqrt(s2 / nd - mean1 * mean1);
        f[5] = m3;
        /* f6: |zero-crossing rate half1 - half2| on mean-removed halves */
        int h = d / 2, zc[2] = {0, 0};
        for (int half = 0; half < 2; half++) {
            int a = half * h, b = half ? d : h, cnt = 0;
            double m = 0;
            for (int j = a; j < b; j++) m += xx[j];
            m /= (b - a);
            for (int j = a; j + 1 < b; j++)
                if ((xx[j] - m) * (xx[j + 1] - m) < 0) cnt++;
            zc[half] = cnt;
        }
        f[6] = fabs(zc[0] / (double)(h - 1) - zc[1] / (double)(d - h - 1));
        /* f7,f8: linear-fit residual max / std */
        double tc[DMAX], mt = (d - 1) / 2.0, mx = 0, num = 0, den = 0;
        for (int j = 0; j < d; j++) { tc[j] = j - mt; mx += xx[j]; }
        mx /= d;
        for (int j = 0; j < d; j++) { num += tc[j] * (xx[j] - mx); den += tc[j] * tc[j]; }
        double slope = num / den, rmax = 0, rs = 0, rs2 = 0;
        for (int j = 0; j < d; j++) {
            double r = xx[j] - mx - slope * tc[j];
            rs += r; rs2 += r * r;
            if (fabs(r) > rmax) rmax = fabs(r);
        }
        f[7] = rmax;
        f[8] = sqrt(rs2 / d - (rs / d) * (rs / d));
        /* f9: range */
        double lo = xx[0], hi = xx[0];
        for (int j = 1; j < d; j++) {
            if (xx[j] < lo) lo = xx[j];
            if (xx[j] > hi) hi = xx[j];
        }
        f[9] = hi - lo;
        double score = bias;
        for (int j = 0; j < F; j++)
            score += w[j] * (float)((f[j] - mu[j]) / sd[j]);
        out = score > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```