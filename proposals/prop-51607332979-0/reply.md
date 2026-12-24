```hypothesis
Family: label-resfeat — handcrafted residual/spectral anomaly features + deterministic logistic head, exported as a small linear model.
Why: the anomalies are structural (spikes, level shifts, frequency changes) on smooth noisy sinusoids, so statistics of
first/second differences, a sliding level-shift statistic, least-squares residual size, and per-half Goertzel spectra
should separate classes far better than a per-byte linear table, which must learn temporal structure from raw lookups.
The model is tiny (19 features), so inference should also be much cheaper per item than the table family.
Result that would show it fails: dev accuracy at or below label-linear's (i.e., no gain over the per-byte linear table),
which would mean the injected anomalies are not captured by these statistics.
```

```python
"""label-resfeat: handcrafted anomaly features (differences, sliding level shift, linear-fit residual,
two-half Goertzel spectra, tail/kurtosis stats) + single-logit logistic head with inverse-frequency
positive weighting. Fully deterministic (no RNG). Features are standardized on train; squares of the
strongest stats are included. Weights: magic 0x41464C31, int32 d, m; float32 mean[m], invstd[m], W[m], b.
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, struct, sys

import numpy as np

LR, L2, STEPS = 0.05, 1e-4, 6000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def goertzel(Vh, h, ks=10):
    n = Vh.shape[0]
    P = np.zeros((n, ks))
    tt = np.arange(h, dtype=np.float64)
    for k in range(1, ks + 1):
        coef = 2.0 * np.cos(2.0 * np.pi * k / h)
        s1 = np.zeros(n)
        s2 = np.zeros(n)
        for t in range(h):
            s0 = Vh[:, t] + coef * s1 - s2
            s2 = s1
            s1 = s0
        P[:, k - 1] = s1 * s1 + s2 * s2 - coef * s1 * s2
    return P


def feats(X):
    d = X.shape[1]
    V = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    mx = np.abs(V).max(1)
    dd = np.diff(V, axis=1)
    d1 = np.abs(dd).max(1)
    d2 = np.abs(V[:, 2:] - 2.0 * V[:, 1:-1] + V[:, :-2]).max(1)
    cs = np.concatenate([np.zeros((V.shape[0], 1)), np.cumsum(V, axis=1)], axis=1)
    best = np.zeros(V.shape[0])
    for s in range(8, d - 7):
        left = cs[:, s] / s
        right = (cs[:, d] - cs[:, s]) / (d - s)
        best = np.maximum(best, np.abs(right - left))
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    tts = (tc * tc).sum()
    slope = (V * tc).sum(1) / tts
    inter = V.mean(1)
    resid = V - inter[:, None] - slope[:, None] * tc
    rmax = np.abs(resid).max(1)
    rstd = resid.std(1)
    h = d // 2
    A1 = np.sqrt(goertzel(V[:, :h], h) + 1e-12)
    A2 = np.sqrt(goertzel(V[:, h:], h) + 1e-12)
    fdiff = np.abs(A1.argmax(1).astype(np.float64) - A2.argmax(1).astype(np.float64))
    specd = np.abs(A1 - A2).sum(1) / (A1.sum(1) + A2.sum(1) + 1e-9)
    mu = V.mean(1)
    sd = V.std(1) + 1e-9
    frac3 = (np.abs(V - mu[:, None]) > 3.0 * sd[:, None]).mean(1)
    kurt = ((V - mu[:, None]) ** 4).mean(1) / sd[:, None] ** 4
    rng = V.max(1) - V.min(1)
    sdd = dd.std(1) + 1e-9
    bigj = (np.abs(dd) > 4.0 * sdd[:, None]).mean(1)
    F = np.stack([mx, d1, d2, best, rmax, rstd, fdiff, specd, frac3, kurt, rng, bigj,
                  mx * mx, d1 * d1, best * best, rmax * rmax, specd * specd,
                  kurt * kurt, rstd * rstd], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    m = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    w = np.where(y > 0.5, (len(y) - y.sum()) / max(y.sum(), 1.0), 1.0)
    W = np.zeros(m)
    b = 0.0
    mM = np.zeros(m)
    vM = np.zeros(m)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        z = Z @ W + b
        p = 1.0 / (1.0 + np.exp(-z))
        g = (p - y) * w / len(y)
        gW = Z.T @ g + L2 * W
        gb = g.sum()
        mM = 0.9 * mM + 0.1 * gW
        vM = 0.999 * vM + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mM / (1 - 0.9 ** t)) / (np.sqrt(vM / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x41464C31, X.shape[1], m)
    out += mu.astype("<f4").tobytes() + (1.0 / sd).astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N — recomputes the handcrafted anomaly features per 64-byte
 * record (mirroring train.py exactly, double precision), applies the stored standardized linear logit,
 * writes one output byte (class 1 if logit > 0). Weights: magic 0x41464C31, int32 d, m;
 * float32 mean[m], invstd[m], W[m], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 64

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

static float rd_f(const unsigned char *p) {
    float v; memcpy(&v, p, 4); return v;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || rd_f == NULL) { }
    int32_t magic; memcpy(&magic, wb, 4);
    int32_t d, m; memcpy(&d, wb + 4, 4); memcpy(&m, wb + 8, 4);
    if (magic != 0x41464C31 || d < 2 || d > MAXD || m < 1 || m > MAXF ||
        nw != 12 + 4L * (3L * m + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const unsigned char *wp = wb + 12;
    float mean[MAXF], isv[MAXF], W[MAXF], bias;
    for (int i = 0; i < m; i++) mean[i] = rd_f(wp + 4 * i);
    wp += 4 * m;
    for (int i = 0; i < m; i++) isv[i] = rd_f(wp + 4 * i);
    wp += 4 * m;
    for (int i = 0; i < m; i++) W[i] = rd_f(wp + 4 * i);
    wp += 4 * m;
    bias = rd_f(wp);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double v[MAXD];
        for (int j = 0; j < d; j++) v[j] = ((double)xi[j] - 127.5) * (8.0 / 255.0);
        double mx = 0.0;
        for (int j = 0; j < d; j++) if (v[j] > mx) mx = v[j]; else if (-v[j] > mx) mx = -v[j];
        double vmu = 0.0;
        for (int j = 0; j < d; j++) vmu += v[j];
        vmu /= d;
        double vsd = 0.0;
        for (int j = 0; j < d; j++) vsd += (v[j] - vmu) * (v[j] - vmu);
        vsd = sqrt(vsd / d) + 1e-9;
        double d1m = 0.0, d1sd = 0.0, d2m = 0.0, bigj = 0.0;
        int nd = d - 1;
        double dd[MAXD];
        for (int j = 0; j < nd; j++) { dd[j] = v[j + 1] - v[j]; d1sd += dd[j] * dd[j]; }
        d1sd = sqrt(d1sd / nd) + 1e-9;
        for (int j = 0; j < nd; j++) {
            double a = dd[j] > 0 ? dd[j] : -dd[j];
            if (a > d1m) d1m = a;
            if (a > 4.0 * d1sd) bigj += 1.0;
        }
        bigj /= nd;
        for (int j = 0; j < d - 2; j++) {
            double a = v[j + 2] - 2.0 * v[j + 1] + v[j];
            if (a > d2m) d2m = a; else if (-a > d2m) d2m = -a;
        }
        double best = 0.0, csum = 0.0;
        for (int s = 8; s <= d - 8; s++) {
            double l = 0.0;
            for (int j = 0; j < s; j++) l += v[j];
            l /= s;
            double r = (csum - 0.0);
            r = 0.0;
            for (int j = s; j < d; j++) r += v[j];
            r /= (d - s);
            double a = r - l; if (a < 0) a = -a;
            if (a > best) best = a;
            (void)csum;
        }
        double tt = 0.0, tc[MAXD], tts = 0.0;
        for (int j = 0; j < d; j++) tt += j;
        tt /= d;
        for (int j = 0; j < d; j++) { tc[j] = j - tt; tts += tc[j] * tc[j]; }
        double slope = 0.0;
        for (int j = 0; j < d; j++) slope += v[j] * tc[j];
        slope /= tts;
        double rmax = 0.0, rs2 = 0.0;
        for (int j = 0; j < d; j++) {
            double e = v[j] - vmu - slope * tc[j];
            rs2 += e * e;
            double a = e > 0 ? e : -e;
            if (a > rmax) rmax = a;
        }
        double rstd = sqrt(rs2 / d);
        int h = d / 2, ks = 10;
        double A1[10], A2[10], s1a = 0.0, s2a = 0.0;
        for (int kk = 1; kk <= ks; kk++) {
            double coef = 2.0 * cos(2.0 * M_PI * kk / h);
            double s1 = 0.0, s2 = 0.0;
            for (int t2 = 0; t2 < h; t2++) {
                double s0 = v[t2] + coef * s1 - s2;
                s2 = s1; s1 = s0;
            }
            double pw = s1 * s1 + s2 * s2 - coef * s1 * s2;
            A1[kk - 1] = sqrt(pw + 1e-12);
            s1a += A1[kk - 1];
        }
        for (int kk = 1; kk <= ks; kk++) {
            double coef = 2.0 * cos(2.0 * M_PI * kk / h);
            double s1 = 0.0, s2 = 0.0;
            for (int t2 = 0; t2 < h; t2++) {
                double s0 = v[h + t2] + coef * s1 - s2;
                s2 = s1; s1 = s0;
            }
            double pw = s1 * s1 + s2 * s2 - coef * s1 * s2;
            A2[kk - 1] = sqrt(pw + 1e-12);
            s2a += A2[kk - 1];
        }
        int k1 = 0, k2 = 0;
        double specd = 0.0;
        for (int kk = 0; kk < ks; kk++) {
            if (A1[kk] > A1[k1]) k1 = kk;
            if (A2[kk] > A2[k2]) k2 = kk;
            double df = A1[kk] - A2[kk];
            specd += df > 0 ? df : -df;
        }
        specd /= (s1a + s2a + 1e-9);
        double fdiff = k1 > k2 ? k1 - k2 : k2 - k1;
        double frac3 = 0.0, kurt = 0.0, vmin = v[0], vmax = v[0];
        for (int j = 0; j < d; j++) {
            if (fabs(v[j] - vmu) > 3.0 * vsd) frac3 += 1.0;
            double u = (v[j] - vmu) / vsd;
            kurt += u * u * u * u;
            if (v[j] < vmin) vmin = v[j];
            if (v[j] > vmax) vmax = v[j];
        }
        frac3 /= d; kurt /= d;
        double rngv = vmax - vmin;
        double f[MAXF];
        int q = 0;
        f[q++] = mx; f[q++] = d1m; f[q++] = d2m; f[q++] = best; f[q++] = rmax; f[q++] = rstd;
        f[q++] = fdiff; f[q++] = specd; f[q++] = frac3; f[q++] = kurt; f[q++] = rngv; f[q++] = bigj;
        f[q++] = mx * mx; f[q++] = d1m * d1m; f[q++] = best * best; f[q++] = rmax * rmax;
        f[q++] = specd * specd; f[q++] = kurt * kurt; f[q++] = rstd * rstd;
        if (q != m) { fprintf(stderr, "feature mismatch\n"); return 3; }
        double z = bias;
        for (int j = 0; j < m; j++) z += W[j] * (f[j] - (double)mean[j]) * (double)isv[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```