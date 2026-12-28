```hypothesis
Family: label-anofeat — a physics/feature-based anomaly detector. Instead of learning raw-byte tables, decode the 64 bytes back to samples and compute 11 hand-crafted statistics that directly match the three injection types: point-spike score (deviation from neighbour average, max |x[t]-(x[t-1]+x[t+1])/2|), level-shift score (max split-mean difference over the window), frequency-change score (zero-crossing-rate difference and high-frequency energy log-ratio between halves), plus noise-scale-normalised roughness stats (max |d1|, max |d2|, kurtosis, range, robust sd). A small logistic regression over these standardised features is trained with full-batch Adam; the decision threshold is tuned on the tuning split (last 20% of train.in) and exported in the weights. Expect it to beat label-linear because the anomalous structures are low-dimensional and explicit, so a linear model on engineered features generalises better from 4000 examples than a 64-input linear map over quantized bytes; cost per item is far lower (O(d) feature math, 11 weights). Falsification: if dev accuracy of anofeat is at or below label-linear's (i.e. the features miss the injected structures or the noise model differs), the family fails.
```
```python
"""label-anofeat: engineered anomaly features + logistic regression for 64-sample byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, stdlib+numpy, single thread)
Features (computed on decoded samples x = v*8/255 - 4, robust sd via MAD):
  mean, sd, max|d1|/rsd, max|d2|/rsd, spike score, level-shift score, zcr-half difference,
  log energy-ratio of |d1| halves, kurtosis, range/rsd, mean|d1|/rsd.
Logistic (full-batch Adam, fixed steps), decision threshold tuned on the tuning split
(last 20% of train.in, file order), then all parameters refit on the full train set.
weights.bin: int32 magic 'ANO1', F, C, 0; float32 mu[F], sd[F], w[F], b, thr."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x314F4E41  # "ANO1"
STEPS, LR = 3000, 0.05


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n, d = X.shape
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    med = np.median(X, axis=1, keepdims=True)
    rsd = 1.4826 * np.median(np.abs(X - med), axis=1)
    rsd = np.where(rsd < 1e-6, 1.0, rsd)
    mean = X.mean(1)
    sd = X.std(1)
    sd = np.where(sd < 1e-9, 1.0, sd)
    maxd1 = np.abs(d1).max(1) / rsd
    maxd2 = np.abs(d2).max(1) / rsd
    spike = np.abs(X[:, 1:-1] - (X[:, :-2] + X[:, 2:]) / 2.0).max(1) / rsd
    csum = np.cumsum(X, axis=1)
    tot = csum[:, -1]
    ms = np.arange(10, d - 9)
    left = csum[:, ms - 1] / ms
    right = (tot[:, None] - csum[:, ms - 1]) / (d - ms)
    shift = np.abs(left - right).max(1) / rsd
    h = d // 2

    def zcr(seg):
        seg = seg - seg.mean(1, keepdims=True)
        s = np.sign(seg)
        return (np.diff(s, axis=1) != 0).sum(1) / (seg.shape[1] - 1)

    zcrd = np.abs(zcr(X[:, :h]) - zcr(X[:, h:]))
    e1 = (d1[:, :h] ** 2).sum(1)
    e2 = (d1[:, h:] ** 2).sum(1)
    logE = np.log((e2 + 1e-9) / (e1 + 1e-9))
    kurt = ((X - mean[:, None]) ** 4).mean(1) / sd ** 4
    rng = (X.max(1) - X.min(1)) / rsd
    meand1 = np.abs(d1).mean(1) / rsd
    return np.stack([mean, sd, maxd1, maxd2, spike, shift, zcrd, logE, kurt, rng, meand1], axis=1)


def fit(Z, y, steps=STEPS, lr=LR):
    n, F = Z.shape
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F)
    mb = vb = 0.0
    yf = y.astype(np.float64)
    for t in range(1, steps + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - yf
        gw = Z.T @ g / n
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb.astype(np.float64) * 8.0 / 255.0 - 4.0
    F_all = feats(X)
    n = len(y)
    ntun = n - n * 4 // 5  # last 20% of train.in, file order
    Zt, yt = F_all[:n - ntun], y[:n - ntun]      # fit threshold on the non-tuning part? no:
    # threshold is tuned on the tuning split only; fit on tuning split for that choice
    Ztun, ytun = F_all[n - ntun:], y[n - ntun:]
    wt, bt = fit(Ztun, ytun)
    mu, sd = F_all.mean(0), F_all.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Zs = (F_all - mu) / sd
    w, b = fit(Zs, y)
    p = 1.0 / (1.0 + np.exp(-(((Zs[n - ntun:] - 0.0) @ w) + b)))  # tuning-split scores of the full model
    cands = np.unique(np.round(p, 6))
    grid = np.concatenate([[0.0], cands])
    best_thr, best_acc = 0.5, -1.0
    for thr in grid:
        acc = ((p >= thr).astype(np.int64) == ytun).mean()
        if acc > best_acc + 1e-12:
            best_acc, best_thr = acc, float(thr)
    out = struct.pack("<4i", MAGIC, F_all.shape[1], card["classes"], 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<2f", b, best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Recomputes the 11 engineered anomaly features per 64-sample window (decoded as v*8/255-4),
 * standardises, applies logistic weights, thresholds at the exported p-threshold.
 * Format: int32 magic 'ANO1', F, C, 0; float32 mu[F], sd[F], w[F], b, thr. Output: 1 byte per item. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 11
#define MAGIC 0x314F4E41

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *v, int d, double *f) {
    double x[512], rsd, mean = 0, sd = 0;
    if (d > 512) d = 512;
    for (int i = 0; i < d; i++) x[i] = v[i] * 8.0 / 255.0 - 4.0;
    for (int i = 0; i < d; i++) mean += x[i];
    mean /= d;
    for (int i = 0; i < d; i++) sd += (x[i] - mean) * (x[i] - mean);
    sd = sqrt(sd / d); if (sd < 1e-9) sd = 1.0;
    /* robust sd via MAD */
    double absdev[512];
    for (int i = 0; i < d; i++) absdev[i] = fabs(x[i] - mean);
    qsort(absdev, d, sizeof(double), cmpd);
    rsd = 1.4826 * absdev[d / 2];
    if (rsd < 1e-6) rsd = 1.0;
    double maxd1 = 0, maxd2 = 0, sumd1 = 0, spike = 0;
    for (int i = 0; i + 1 < d; i++) {
        double a = fabs(x[i + 1] - x[i]);
        sumd1 += a; if (a > maxd1) maxd1 = a;
    }
    for (int i = 0; i + 2 < d; i++) {
        double a = fabs(x[i + 2] - 2 * x[i + 1] + x[i]);
        if (a > maxd2) maxd2 = a;
    }
    for (int i = 1; i + 1 < d; i++) {
        double a = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2.0);
        if (a > spike) spike = a;
    }
    /* level shift: max |mean(left) - mean(right)| over split points 10..d-10 */
    double tot = 0;
    for (int i = 0; i < d; i++) tot += x[i];
    double shift = 0, csum = 0;
    for (int m = 10; m <= d - 10; m++) {
        csum += x[m - 1];
        double l = csum / m, r = (tot - csum) / (d - m);
        double a = fabs(l - r);
        if (a > shift) shift = a;
    }
    /* zcr of detrended halves + d1 energy halves */
    int h = d / 2, z1 = 0, z2 = 0;
    double e1 = 0, e2 = 0, m1 = 0, m2 = 0;
    for (int i = 0; i < h; i++) m1 += x[i];
    for (int i = h; i < d; i++) m2 += x[i];
    m1 /= h; m2 /= (d - h);
    for (int i = 0; i + 1 < h; i++) {
        int s0 = (x[i] - m1 > 0) - (x[i] - m1 < 0);
        int s1 = (x[i + 1] - m1 > 0) - (x[i + 1] - m1 < 0);
        if (s0 != s1) z1++;
    }
    for (int i = h; i + 1 < d; i++) {
        int s0 = (x[i] - m2 > 0) - (x[i] - m2 < 0);
        int s1 = (x[i + 1] - m2 > 0) - (x[i + 1] - m2 < 0);
        if (s0 != s1) z2++;
    }
    for (int i = 0; i + 1 < h; i++) e1 += (x[i + 1] - x[i]) * (x[i + 1] - x[i]);
    for (int i = h; i + 1 < d; i++) e2 += (x[i + 1] - x[i]) * (x[i + 1] - x[i]);
    double zcr1 = (h > 1) ? (double)z1 / (h - 1) : 0.0;
    double zcr2 = (d - h > 1) ? (double)z2 / (d - h - 1) : 0.0;
    double logE = log((e2 + 1e-9) / (e1 + 1e-9));
    double kurt = 0, lo = x[0], hi = x[0];
    for (int i = 0; i < d; i++) {
        double u = x[i] - mean;
        kurt += u * u * u * u;
        if (x[i] < lo) lo = x[i];
        if (x[i] > hi) hi = x[i];
    }
    kurt /= d * sd * sd * sd * sd;
    f[0] = mean; f[1] = sd; f[2] = maxd1 / rsd; f[3] = maxd2 / rsd; f[4] = spike / rsd;
    f[5] = shift / rsd; f[6] = fabs(zcr1 - zcr2); f[7] = logE; f[8] = kurt;
    f[9] = (hi - lo) / rsd; f[10] = (d > 1 ? sumd1 / (d - 1) : 0.0) / rsd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int Fw = hd[1], C = hd[2];
    if (Fw != F || C != 2 || nw != 16L + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *w = sd + F;
    float b = w[F], thr = w[F + 1];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, expected 64\n", i, k); return 3; }
        double f[F], z = b;
        features(xi, (int)k, f);
        for (int j = 0; j < F; j++) {
            double s = sd[j] < 1e-9f ? 1.0 : sd[j];
            z += w[j] * ((f[j] - mu[j]) / s);
        }
        double p = 1.0 / (1.0 + exp(-z));
        unsigned char out = p >= (double)thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```