```hypothesis
Family: label-features-lr — handcrafted signal-descriptor features (moments, median/boxcar residuals, half-window
stats, difference energies, zero-crossing asymmetry, quadratic-fit residual) + class-weighted logistic regression.
Why: the anomalies are defined structurally (a single ±8sd spike, a +6sd level shift, a frequency change), so a
small set of interpretable window statistics separates them far better than a linear model on raw bytes
(label-linear), while inference stays O(64) per item. Injected spikes are caught by the boxcar-residual feature,
level shifts by the half-mean/half-std features, frequency changes by the difference-energy ratio and
zero-crossing asymmetry; the quadratic-fit residual catches smooth-curve departures. Class weights (~1:9.5)
handle the 10% positive rate. Failure mode: if dev accuracy does not exceed label-linear (or cost per item is
not lower), the descriptors do not capture the injected anomaly types and the family should be dropped.
```
```python
"""label-features-lr: handcrafted window descriptors + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy, single thread)
Features (double precision, mirrored exactly in infer.c): mean, std, range/std, max |x-median|,
max |x - centered boxcar-5 mean|, |mean(h1)-mean(h2)|, std(h1), std(h2),
log(rms-diff(h2)/rms-diff(h1)), |zero-crossings(h1)-zero-crossings(h2)|, max |residual vs quadratic fit|,
max |second difference|. Standardized on train; softmax regression, class weights n/(2*n_c), full-batch GD.
weights.bin: int32 magic 0x31534646, nf, C; float32 mu[nf], sd[nf], W[C][nf], b[C]."""
import json, struct, sys

import numpy as np

MAGIC = 0x31534646
ITERS, LR, L2 = 3000, 0.5, 1e-4


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def quad_resid_max(v):
    n = v.shape[1]
    t = (np.arange(n, dtype=np.float64) - (n - 1) / 2.0) / ((n - 1) / 2.0)
    A = np.stack([np.ones_like(t), t, t * t], axis=1)
    XtX = A.T @ A
    coef = np.linalg.solve(XtX, A.T @ v.T).T          # (n,3)
    resid = v - coef @ A.T
    return np.abs(resid).max(axis=1)


def features(X):
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, L = v.shape
    mean = v.mean(axis=1)
    std = v.std(axis=1)
    med = np.median(v, axis=1)
    mad = np.abs(v - med[:, None]).max(axis=1)
    cs = np.concatenate([np.zeros((n, 1)), np.cumsum(v, axis=1)], axis=1)
    idx = np.arange(L)
    lo = np.maximum(idx - 2, 0)
    hi = np.minimum(idx + 2, L - 1)
    cnt = (hi - lo + 1).astype(np.float64)
    ma = (cs[:, hi + 1] - cs[:, lo]) / cnt
    spike = np.abs(v - ma).max(axis=1)
    h1, h2 = v[:, :L // 2], v[:, L // 2:]
    dm = np.abs(h1.mean(axis=1) - h2.mean(axis=1))
    sd1 = h1.std(axis=1)
    sd2 = h2.std(axis=1)
    e1 = np.sqrt((np.diff(h1, n=1, axis=1) ** 2).mean(axis=1))
    e2 = np.sqrt((np.diff(h2, n=1, axis=1) ** 2).mean(axis=1))
    lr = np.log((e2 + 1e-6) / (e1 + 1e-6))
    zc1 = ((h1[:, :-1] - mean[:, None]) * (h1[:, 1:] - mean[:, None]) < 0).sum(axis=1).astype(np.float64)
    zc2 = ((h2[:, :-1] - mean[:, None]) * (h2[:, 1:] - mean[:, None]) < 0).sum(axis=1).astype(np.float64)
    zcd = np.abs(zc1 - zc2)
    rng = v.max(axis=1) - v.min(axis=1)
    d2 = np.abs(np.diff(v, n=2, axis=1)).max(axis=1)
    qr = quad_resid_max(v)
    return np.stack([mean, std, rng / (std + 1e-6), mad, spike, dm, sd1, sd2, lr, zcd, qr, d2], axis=1)


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = 2
    F = features(X)
    nf = F.shape[1]
    mu, sd = F.mean(axis=0), F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    cw = np.array([len(y) / (2.0 * max((y == c).sum(), 1)) for c in range(C)])
    W = np.zeros((C, nf))
    b = np.zeros(C)
    n = len(y)
    sw = cw[y].sum()
    for _ in range(ITERS):
        s = Z @ W.T + b
        s -= s.max(axis=1, keepdims=True)
        p = np.exp(s)
        p /= p.sum(axis=1, keepdims=True)
        g = p.copy()
        g[np.arange(n), y] -= 1.0
        g *= cw[y][:, None]
        g /= sw
        gW = g.T @ Z + L2 * W
        gb = g.sum(axis=0)
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<2i", MAGIC, nf) + struct.pack("<i", C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-features-lr: ./infer weights.bin in.rec N
 * Recomputes the same 12 window descriptors as train.py (double precision) and classifies with a
 * softmax over standardized features. Output: one byte per record, the argmax class (first max wins). */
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

#define D 64
#define NF 12

/* solve 3x3 system by Gaussian elimination with partial pivoting */
static void solve3(double A[3][3], double b[3], double x[3]) {
    for (int c = 0; c < 3; c++) {
        int p = c;
        for (int r = c + 1; r < 3; r++) if (fabs(A[r][c]) > fabs(A[p][c])) p = r;
        for (int j = 0; j < 3; j++) { double t = A[c][j]; A[c][j] = A[p][j]; A[p][j] = t; }
        double t = b[c]; b[c] = b[p]; b[p] = t;
        for (int r = c + 1; r < 3; r++) {
            double m = A[r][c] / A[c][c];
            for (int j = c; j < 3; j++) A[r][j] -= m * A[c][j];
            b[r] -= m * b[c];
        }
    }
    for (int r = 2; r >= 0; r--) {
        double s = b[r];
        for (int j = r + 1; j < 3; j++) s -= A[r][j] * x[j];
        x[r] = s / A[r][r];
    }
}

static void feat(const unsigned char *xi, double f[NF]) {
    double v[D], cs[D + 1], mean = 0, m2 = 0;
    cs[0] = 0.0;
    for (int i = 0; i < D; i++) {
        v[i] = (double)xi[i] / 255.0 * 8.0 - 4.0;
        mean += v[i];
        cs[i + 1] = cs[i] + v[i];
    }
    mean /= D;
    for (int i = 0; i < D; i++) m2 += (v[i] - mean) * (v[i] - mean);
    double std = sqrt(m2 / D);
    /* median */
    double srt[D];
    memcpy(srt, v, sizeof(v));
    for (int i = 0; i < D; i++) for (int j = i + 1; j < D; j++) if (srt[j] < srt[i]) { double t = srt[i]; srt[i] = srt[j]; srt[j] = t; }
    double med = 0.5 * (srt[31] + srt[32]);
    double mad = 0, spike = 0, d2max = 0, vmin = v[0], vmax = v[0];
    for (int i = 0; i < D; i++) {
        double a = fabs(v[i] - med); if (a > mad) mad = a;
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > D - 1 ? D - 1 : i + 2;
        double ma = (cs[hi + 1] - cs[lo]) / (double)(hi - lo + 1);
        a = fabs(v[i] - ma); if (a > spike) spike = a;
        if (v[i] < vmin) vmin = v[i];
        if (v[i] > vmax) vmax = v[i];
        if (i >= 2) { a = fabs(v[i] - 2 * v[i - 1] + v[i - 2]); if (a > d2max) d2max = a; }
    }
    /* halves */
    double m1 = 0, m2h = 0, s1 = 0, s2 = 0, e1 = 0, e2 = 0;
    for (int i = 0; i < 32; i++) m1 += v[i];
    for (int i = 32; i < 64; i++) m2h += v[i];
    m1 /= 32.0; m2h /= 32.0;
    for (int i = 0; i < 32; i++) s1 += (v[i] - m1) * (v[i] - m1);
    for (int i = 32; i < 64; i++) s2 += (v[i] - m2h) * (v[i] - m2h);
    s1 = sqrt(s1 / 32.0); s2 = sqrt(s2 / 32.0);
    for (int i = 1; i < 32; i++) e1 += (v[i] - v[i - 1]) * (v[i] - v[i - 1]);
    for (int i = 33; i < 64; i++) e2 += (v[i] - v[i - 1]) * (v[i] - v[i - 1]);
    e1 = sqrt(e1 / 31.0); e2 = sqrt(e2 / 31.0);
    int zc1 = 0, zc2 = 0;
    for (int i = 0; i < 31; i++) if ((v[i] - mean) * (v[i + 1] - mean) < 0) zc1++;
    for (int i = 32; i < 63; i++) if ((v[i] - mean) * (v[i + 1] - mean) < 0) zc2++;
    /* quadratic fit residual: normal equations over t_i = (i-31.5)/31.5 */
    double A[3][3] = {{0}}, b3[3] = {0};
    for (int i = 0; i < D; i++) {
        double t = ((double)i - 31.5) / 31.5;
        double basis[3] = {1.0, t, t * t};
        for (int r = 0; r < 3; r++) {
            for (int c = 0; c < 3; c++) A[r][c] += basis[r] * basis[c];
            b3[r] += basis[r] * v[i];
        }
    }
    double coef[3];
    solve3(A, b3, coef);
    double qr = 0;
    for (int i = 0; i < D; i++) {
        double t = ((double)i - 31.5) / 31.5;
        double r = fabs(v[i] - (coef[0] + coef[1] * t + coef[2] * t * t));
        if (r > qr) qr = r;
    }
    f[0] = mean; f[1] = std; f[2] = (vmax - vmin) / (std + 1e-6); f[3] = mad;
    f[4] = spike; f[5] = fabs(m1 - m2h); f[6] = s1; f[7] = s2;
    f[8] = log((e2 + 1e-6) / (e1 + 1e-6)); f[9] = (double)(zc1 > zc2 ? zc1 - zc2 : zc2 - zc1);
    f[10] = qr; f[11] = d2max;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x31534646 || nf != NF || C != 2) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 12L + 4L * (nf * 2 + (long)nf * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        feat(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < NF; j++)
                s += (double)W[(long)c * nf + j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```