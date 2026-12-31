```hypothesis
Family: label-statfeat — hand-crafted statistical anomaly features + standardized softmax logistic regression.
Why: the anomalies are spike (+-8 sd), level shift (+6 sd), frequency change; all three are captured by a few
statistics of the de-quantized window (detrended residual max, second-difference max, half-window mean/std gaps,
half-window autocorrelation/zero-crossing rates). A linear model on ~28 such features should beat label-linear's
raw-byte tables (which must learn these statistics implicitly) and match anofeat/sigfeat (~0.98) at far lower
inference cost (~1-2k instructions/item: 64-byte pass computing features, then a 28-dot product).
Result that would show it does not: dev accuracy at or below label-linear's, or features that fire on the noisy
sinusoid baselines as often as on true anomalies (accuracy near the 0.905 majority floor).
```
```python
"""label-statfeat: statistical anomaly features + standardized softmax logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed from the de-quantized 64 samples (v = b*8/255 - 4): mean, std, linear-trend residual
stats, first/second differences, half-window mean/std gaps, lag-1 autocorrelation and zero-crossing rates
(whole window and each half), median-based deviations; plus squares of the shape features. Standardized with
training mu/sd, then softmax regression (Adam, full-batch, fixed epochs).
weights.bin: int32 magic 0x46415431, d, F, C; float32 mu[F-1], sd[F-1], w[C][F] (last feature column is bias)."""
import json, struct, sys

import numpy as np

SEED, EPOCHS, LR, L2 = 1, 400, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    n = len(v)
    f = [v.mean(), v.std()]
    t = np.arange(n, dtype=np.float64)
    tc = t - t.mean()
    slope = (tc @ (v - v.mean())) / (tc @ tc)
    r = v - (v.mean() + slope * tc)
    f += [r.std(), np.abs(r).max()]
    d1 = np.diff(v)
    d2 = np.diff(v, 2)
    f += [np.abs(d1).mean(), np.abs(d2).max()]
    h = n // 2
    f += [v[:h].mean() - v[h:].mean(), v[:h].std() - v[h:].std()]
    def ac1(x):
        x = x - x.mean()
        den = x @ x
        return (x[:-1] @ x[1:]) / den if den > 0 else 0.0
    def zc(x):
        s = np.signbit(x)
        return np.count_nonzero(s[:-1] != s[1:]) / (len(x) - 1)
    f += [ac1(r), ac1(v[:h]), ac1(v[h:]), zc(r), zc(r[:h]), zc(r[h:])]
    med = np.median(v)
    f += [np.abs(v - med).max(), np.abs(v - med).mean()]
    sq = [f[2] ** 2, f[3] ** 2, f[5] ** 2, f[6] ** 2, f[7] ** 2,
          f[8] ** 2, f[9] ** 2, f[10] ** 2, f[11] ** 2, f[12] ** 2,
          f[13] ** 2, f[14] ** 2, f[15] ** 2]
    return f + sq


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Z = np.array([features(v) for v in V])
    mu, sd = Z.mean(0), Z.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Zs = np.concatenate([(Z - mu) / sd, np.ones((len(Z), 1))], axis=1)
    F = Zs.shape[1]
    rng = np.random.default_rng(SEED)
    W = np.zeros((F, C))
    m = np.zeros_like(W)
    s2 = np.zeros_like(W)
    n = len(Zs)
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    for t in range(1, EPOCHS + 1):
        S = Zs @ W
        S -= S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y) / n
        g = Zs.T @ G + L2 * W
        m = 0.9 * m + 0.1 * g
        s2 = 0.999 * s2 + 0.001 * g * g
        W -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(s2 / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x46415431, d, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-statfeat infer: ./infer weights.bin in.rec N
 * Recomputes the statistical features of train.py in double precision, standardizes with the stored
 * mu/sd, and takes the argmax of the linear scores. Weights file: int32 magic 0x46415431, d, F, C;
 * float32 mu[F-1], sd[F-1], w[C][F] (column F-1 is bias). Output: one byte per record, the class. */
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

#define NF 16

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* features: 16 base stats then 13 squares, same order as train.py */
static void feats(const unsigned char *xb, int n, double *f) {
    double v[256], r[256], r1[256], r2[256];
    if (n > 256) n = 256;
    for (int i = 0; i < n; i++) v[i] = xb[i] * (8.0 / 255.0) - 4.0;
    double mean = 0, m2 = 0;
    for (int i = 0; i < n; i++) mean += v[i];
    mean /= n;
    for (int i = 0; i < n; i++) m2 += (v[i] - mean) * (v[i] - mean);
    double std = sqrt(m2 / n);
    /* linear detrend */
    double tc = 0.0, tv = 0.0, tt = 0.0;
    for (int i = 0; i < n; i++) { double c = i - (n - 1) / 2.0; tc += c * c; tc = tc; tt += c * c; }
    tc = 0.0; tv = 0.0;
    for (int i = 0; i < n; i++) { double c = i - (n - 1) / 2.0; tc += c * c; tv += c * (v[i] - mean); }
    double slope = tv / tc;
    m2 = 0.0; double amax = 0.0;
    for (int i = 0; i < n; i++) {
        r[i] = v[i] - (mean + slope * (i - (n - 1) / 2.0));
        m2 += r[i] * r[i];
        if (fabs(r[i]) > amax) amax = fabs(r[i]);
    }
    double rstd = sqrt(m2 / n);
    double ad1 = 0.0, ad2max = 0.0;
    for (int i = 0; i + 1 < n; i++) ad1 += fabs(v[i + 1] - v[i]);
    ad1 /= n > 1 ? n - 1 : 1;
    for (int i = 0; i + 2 < n; i++) {
        double a = fabs(v[i + 2] - 2 * v[i + 1] + v[i]);
        if (a > ad2max) ad2max = a;
    }
    int h = n / 2;
    double m1 = 0, m2h = 0, s1 = 0, s2h = 0;
    for (int i = 0; i < h; i++) { m1 += v[i]; s1 += v[i] * v[i]; m2h += v[h + i]; s2h += v[h + i] * v[h + i]; }
    m1 /= h; m2h /= h;
    s1 = sqrt(s1 / h - m1 * m1); s2h = sqrt(s2h / h - m2h * m2h);
    /* lag-1 autocorrelation and zero-crossing rate of centered series */
    double num = 0, den = 0, tot = 0;
    int zc = 0;
    for (int i = 0; i < n; i++) { r1[i] = r[i]; den += r[i] * r[i]; }
    for (int i = 0; i + 1 < n; i++) { num += r1[i] * r1[i + 1]; if ((r1[i] < 0) != (r1[i + 1] < 0)) zc++; }
    double ac1w = den > 0 ? num / den : 0.0;
    double zcw = (double)zc / (n > 1 ? n - 1 : 1);
    num = 0; den = 0; zc = 0;
    for (int i = 0; i < h; i++) den += r1[i] * r1[i];
    for (int i = 0; i + 1 < h; i++) { num += r1[i] * r1[i + 1]; if ((r1[i] < 0) != (r1[i + 1] < 0)) zc++; }
    double ac1a = den > 0 ? num / den : 0.0, zca = (double)zc / (h > 1 ? h - 1 : 1);
    num = 0; den = 0; zc = 0;
    for (int i = h; i < n; i++) den += r1[i] * r1[i];
    for (int i = h; i + 1 < n; i++) { num += r1[i] * r1[i + 1]; if ((r1[i] < 0) != (r1[i + 1] < 0)) zc++; }
    double ac1b = den > 0 ? num / den : 0.0, zcb = (double)zc / (n - h > 1 ? n - h - 1 : 1);
    /* median of v */
    double vs[256];
    memcpy(vs, v, sizeof(double) * n);
    qsort(vs, n, sizeof(double), cmpd);
    double med = n % 2 ? vs[n / 2] : 0.5 * (vs[n / 2 - 1] + vs[n / 2]);
    double dmmax = 0, dmmean = 0;
    for (int i = 0; i < n; i++) {
        double a = fabs(v[i] - med);
        if (a > dmmax) dmmax = a;
        dmmean += a;
    }
    dmmean /= n;
    double base[NF] = {mean, std, rstd, amax, ad1, ad2max, m1 - m2h, s1 - s2h,
                       ac1w, ac1a, ac1b, zcw, zca, zcb, dmmax, dmmean};
    for (int i = 0; i < NF; i++) f[i] = base[i];
    for (int i = 0; i < 13; i++) f[NF + i] = base[2 + i] * base[2 + i];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46415431) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 256 || C < 1 || C > 256 || F != NF + 13 + 1 ||
        nw != 16L + 4L * (2L * (F - 1) + (long)C * F)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + (F - 1), *W = sd + (F - 1);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[64], sc[256];
    unsigned char bestb[1];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        for (int j = 0; j < F - 1; j++) {
            double s = f[j] - mu[j];
            s /= sd[j] > 0 ? sd[j] : 1.0;
            f[j] = s;
        }
        f[F - 1] = 1.0;
        int best = 0;
        for (int c = 0; c < C; c++) {
            double s = 0;
            for (int j = 0; j < F; j++) s += f[j] * W[(long)c * F + j];
            sc[c] = s;
            if (c > 0 && s > sc[best]) best = c;
        }
        bestb[0] = (unsigned char)best;
        put_rec(stdout, bestb, 1);
    }
    return 0;
}
```