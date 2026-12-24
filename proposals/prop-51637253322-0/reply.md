```hypothesis
Family: label-resfeat — robust residual/spectral features plus a logistic head, trained in numpy, evaluated in C.
Anomaly windows here carry injected spikes (huge second differences vs robust noise scale), level shifts (a split-point
mean jump), or frequency changes (dominant-bin and amplitude changes between halves). A per-byte table model
(label-linear) must learn these position-dependent patterns implicitly; explicit features measure each anomaly type
directly with only 9 numbers, so a small linear head should generalise better from 4000 examples.
Training: deterministic full-batch Adam logistic regression (zero init, no RNG) on standardised features; the decision
threshold is tuned for accuracy on the tuning split (last 20% of train.in by file order), then the final model is fit on
all of train.in. Weights are tiny (132 bytes), so inference is a few hundred flops per item — far cheaper than tables.
Failure mode: if dev accuracy of the feature model is <= label-linear's, the features miss what the injected anomalies
actually look like and the family should be dropped.
```

```python
"""label-resfeat: robust residual/spectral anomaly features + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, no RNG, single process)
Features (float64, from decoded samples y = x*8/255 - 4):
 0 robust noise sd (MAD of first differences /sqrt2)
 1,2 largest and 2nd largest |second difference| / robust sd of second differences (spike score)
 3 fraction of |second differences| > 4 robust sd (spike count)
 4 max over split points t=16..48 of |mean(y[:t])-mean(y[t:])| / (sd * sqrt(1/t+1/(64-t))) (level shift)
 5 high-frequency spectral energy ratio, bins 16..32 of the 64-point periodogram (Parseval denominator)
 6 |argmax freq bin first half - argmax freq bin second half| (frequency change)
 7 |amplitude(first half) - amplitude(second half)| / sd
 8 max |y - median| / sd
Weights format: int32 magic 0x52463131, nfeat, 0, 0; then float32 thr, mu[nf], sd[nf], w[nf], b.
Predict 1 iff b + sum w_i * (f_i - mu_i)/sd_i > thr. Threshold tuned on the tuning split (last 20%)."""
import json, math, struct, sys

import numpy as np

NF = 9
STEPS, LR, L2 = 4000, 0.08, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    Y = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = Y.shape[0]
    d1 = np.diff(Y, axis=1)
    d2 = np.diff(Y, n=2, axis=1)
    med1 = np.median(d1, axis=1, keepdims=True)
    sig = np.maximum(1.4826 * np.median(np.abs(d1 - med1), axis=1) / math.sqrt(2.0), 1e-3)
    med2 = np.median(d2, axis=1, keepdims=True)
    sig2 = np.maximum(1.4826 * np.median(np.abs(d2 - med2), axis=1) / math.sqrt(6.0), 1e-3)
    ad2 = np.abs(d2)
    srt = np.sort(ad2, axis=1)
    f = np.empty((n, NF))
    f[:, 0] = sig
    f[:, 1] = srt[:, -1] / sig2
    f[:, 2] = srt[:, -2] / sig2
    f[:, 3] = (ad2 > 4.0 * sig2).mean(axis=1)
    cs = np.cumsum(Y, axis=1)
    tot = cs[:, -1]
    best = np.zeros(n)
    for t in range(16, 49):
        m1 = cs[:, t - 1] / t
        m2 = (tot - cs[:, t - 1]) / (64 - t)
        sc = np.abs(m1 - m2) / (sig * np.sqrt(1.0 / t + 1.0 / (64 - t)))
        best = np.maximum(best, sc)
    f[:, 4] = best
    F = np.abs(np.fft.rfft(Y, axis=1)) ** 2
    f[:, 5] = F[:, 16:].sum(axis=1) / np.maximum(F.sum(axis=1), 1e-12)
    A1 = np.abs(np.fft.rfft(Y[:, :32], axis=1))[:, 1:16]
    A2 = np.abs(np.fft.rfft(Y[:, 32:], axis=1))[:, 1:16]
    f[:, 6] = np.abs(A1.argmax(axis=1) - A2.argmax(axis=1)).astype(np.float64)
    f[:, 7] = np.abs(2.0 * A1.max(axis=1) / 32.0 - 2.0 * A2.max(axis=1) / 32.0) / sig
    med = np.median(Y, axis=1, keepdims=True)
    f[:, 8] = np.abs(Y - med).max(axis=1) / sig
    return f


def fit_logistic(F, y):
    n, d = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (F - mu) / sd
    Zb = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(d + 1)
    m = np.zeros(d + 1)
    v = np.zeros(d + 1)
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-Zb @ w))
        g = Zb.T @ (p - y) / n
        g[:d] += L2 * w[:d]
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    return mu, sd, w


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    split = (n * 4) // 5  # tuning split: last 20% by file order

    F = features(X)
    mu, sd, w = fit_logistic(F[:split], y[:split])
    Zb = np.concatenate([(F[:split] - mu) / sd, np.ones((split, 1))], axis=1)
    s_tr = Zb @ w
    Zt = np.concatenate([(F[split:] - mu) / sd, np.ones((n - split, 1))], axis=1)
    s_tu = Zt @ w
    yt = y[split:]
    grid = np.unique(np.concatenate([np.quantile(s_tu, np.linspace(0.0, 1.0, 401)), s_tu, s_tr]))
    best_thr, best_acc = 0.0, -1.0
    for thr in grid[::-1]:  # descending: first tie wins = larger threshold (fewer positives)
        acc = ((s_tu > thr).astype(np.float64) == yt).mean()
        if acc > best_acc:
            best_acc, best_thr = acc, thr

    mu, sd, w = fit_logistic(F, y)  # final model on all of train
    out = struct.pack("<4i", 0x52463131, NF, 0, 0)
    out += struct.pack("<f", np.float32(best_thr))
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + struct.pack("<f", np.float32(w[NF]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat inference: ./infer weights.bin in.rec N
 * Recomputes the 9 robust/spectral features per 64-byte window in double precision and applies a
 * thresholded linear head. Weights format: see train.py (132 bytes for 9 features). */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 9
#define MAGI 0x52463131

static double C64[17 * 64], S64[17 * 64], C32[15 * 32], S32[15 * 32];

static void init_tables(void) {
    for (int k = 16; k <= 32; k++)
        for (int t = 0; t < 64; t++) {
            double a = 2.0 * M_PI * k * t / 64.0;
            C64[(k - 16) * 64 + t] = cos(a);
            S64[(k - 16) * 64 + t] = sin(a);
        }
    for (int k = 1; k <= 15; k++)
        for (int t = 0; t < 32; t++) {
            double a = 2.0 * M_PI * k * t / 32.0;
            C32[(k - 1) * 32 + t] = cos(a);
            S32[(k - 1) * 32 + t] = sin(a);
        }
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* median matching numpy (even n: mean of two middles); sorts a copy in tmp */
static double median(const double *a, int n, double *tmp) {
    memcpy(tmp, a, sizeof(double) * (size_t)n);
    qsort(tmp, (size_t)n, sizeof(double), cmpd);
    if (n & 1) return tmp[n / 2];
    return 0.5 * (tmp[n / 2 - 1] + tmp[n / 2]);
}

static void feats(const unsigned char *xb, double *f) {
    double Y[64], d1[63], d2[62], a2[62], t1[63], t2[62], t3[64], cs[64];
    for (int j = 0; j < 64; j++) Y[j] = xb[j] * 8.0 / 255.0 - 4.0;
    for (int j = 0; j < 63; j++) d1[j] = Y[j + 1] - Y[j];
    for (int j = 0; j < 62; j++) d2[j] = Y[j + 2] - 2.0 * Y[j + 1] + Y[j];

    double med1 = median(d1, 63, t1);
    for (int j = 0; j < 63; j++) t1[j] = fabs(d1[j] - med1);
    double sig = 1.4826 * median(t1, 63, t3) / sqrt(2.0);
    if (sig < 1e-3) sig = 1e-3;
    double med2 = median(d2, 62, t2);
    for (int j = 0; j < 62; j++) { t2[j] = fabs(d2[j] - med2); a2[j] = fabs(d2[j]); }
    double sig2 = 1.4826 * median(t2, 62, t3) / sqrt(6.0);
    if (sig2 < 1e-3) sig2 = 1e-3;
    qsort(a2, 62, sizeof(double), cmpd);

    f[0] = sig;
    f[1] = a2[61] / sig2;
    f[2] = a2[60] / sig2;
    long cnt = 0;
    for (int j = 0; j < 62; j++) if (fabs(d2[j]) > 4.0 * sig2) cnt++;
    f[3] = (double)cnt / 62.0;

    cs[0] = Y[0];
    for (int j = 1; j < 64; j++) cs[j] = cs[j - 1] + Y[j];
    double best = 0.0;
    for (int t = 16; t <= 48; t++) {
        double m1 = cs[t - 1] / t, m2 = (cs[63] - cs[t - 1]) / (64 - t);
        double sc = fabs(m1 - m2) / (sig * sqrt(1.0 / t + 1.0 / (64 - t)));
        if (sc > best) best = sc;
    }
    f[4] = best;

    double sx = 0.0, hi = 0.0;
    for (int j = 0; j < 64; j++) sx += Y[j] * Y[j];
    for (int k = 16; k <= 32; k++) {
        double re = 0.0, im = 0.0;
        const double *c = C64 + (k - 16) * 64, *s = S64 + (k - 16) * 64;
        for (int t = 0; t < 64; t++) { re += Y[t] * c[t]; im += Y[t] * s[t]; }
        hi += re * re + im * im;
    }
    f[5] = hi / (64.0 * sx + 1e-12);

    int k1 = 1, k2 = 1;
    double m1m = -1.0, m2m = -1.0;
    for (int k = 1; k <= 15; k++) {
        double r1 = 0.0, i1 = 0.0, r2 = 0.0, i2 = 0.0;
        const double *c = C32 + (k - 1) * 32, *s = S32 + (k - 1) * 32;
        for (int t = 0; t < 32; t++) {
            r1 += Y[t] * c[t]; i1 += Y[t] * s[t];
            r2 += Y[32 + t] * c[t]; i2 += Y[32 + t] * s[t];
        }
        double p1 = sqrt(r1 * r1 + i1 * i1), p2 = sqrt(r2 * r2 + i2 * i2);
        if (p1 > m1m) { m1m = p1; k1 = k; }
        if (p2 > m2m) { m2m = p2; k2 = k; }
    }
    f[6] = fabs((double)(k1 - k2));
    f[7] = fabs(2.0 * m1m / 32.0 - 2.0 * m2m / 32.0) / sig;

    double medy = median(Y, 64, t3), mx = 0.0;
    for (int j = 0; j < 64; j++) {
        double a = fabs(Y[j] - medy);
        if (a > mx) mx = a;
    }
    f[8] = mx / sig;
}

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_tables();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t nf = 0, m = 0;
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&m, wb, 4); memcpy(&nf, wb + 4, 4);
    if (m != MAGI || nf < 1 || nf > 64 || nw != 16 + 4L * (3 * nf + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *p = (const float *)(wb + 16);
    float thr = p[0];
    const float *mu = p + 1, *sd = mu + nf, *w = sd + nf, *bp = w + nf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        feats(xi, f);
        double s = (double)*bp;
        for (int j = 0; j < nf; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = (s > (double)thr) ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, out};
        fwrite(rec, 1, 5, stdout);
    }
    return 0;
}
```