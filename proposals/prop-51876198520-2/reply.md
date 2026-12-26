```hypothesis
Family: label-statfeat — an interpretable anomaly-feature logistic model for fixed 64-byte windows.
Instead of learning byte lookup tables (label-linear), we handcraft 16 statistics that directly match the
card's three anomaly types: spike (max deviation from a 4-neighbour mean), level shift (max split-point
mean difference), frequency change (zero-crossing counts and half-split difference), plus shape stats
(std, first/second differences, skew, kurtosis, lag-1 autocorrelation, trend slope). A logistic head with
a positive-class weight tuned only on the tuning split handles the ~10% imbalance.
Why: the anomalies are localized, parametric corruptions of a smooth sinusoid, so these statistics should
separate classes far better than a linear model over raw byte tables, while inference stays O(64) flops
with a tiny weights file (16 features). If dev accuracy does not beat label-linear (or cost per item is
not clearly lower at matched accuracy), the feature set is not capturing the injections and the family fails.
Deterministic: fixed seed, single-threaded numpy, byte-identical weights on reruns.
```

```python
"""label-statfeat: handcrafted anomaly statistics + logistic head for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
16 features per window: mean, std, range, max|d1|, mean|d1|, std(d1), max|d2|, spike (max |x - 4-neighbour
mean|), max split-point mean gap (level shift), zero-crossing count of the mean-centred signal, |first-half
zc - second-half zc| (frequency change), skew, kurtosis, max|z-score|, lag-1 autocorrelation, trend slope
(in sd units per half window). Features standardized by train stats; weighted logistic (Adam, minibatch 64).
Positive-class weight chosen from a fixed grid on the tuning split (last 20% of train.in, file order), then
retrained on all of train. Weights file: int32 magic 0x46535431, F, C=2, 0; float32 mu[F], isd[F], w[F], b."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x46535431
SEED, LR, L2, BATCH, EPOCHS = 1, 0.03, 1e-4, 64, 150
GRID = [1.0, 2.0, 4.0, 8.0, 16.0]
F = 16


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    # x: (n, 64) float64
    mu = x.mean(1, keepdims=True)
    c = x - mu
    var = (c * c).mean(1)
    sd = np.sqrt(var)
    sds = np.where(sd > 0, sd, 1.0)[:, None]
    d1 = np.diff(x, 1, axis=1)
    d2 = np.diff(x, 2, axis=1)
    xp = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    nm = (xp[:, :-4] + xp[:, 1:-3] + xp[:, 3:-1] + xp[:, 4:]) / 4.0
    spike = np.abs(x - nm).max(1)
    cs = np.cumsum(x, 1)
    S = cs[:, -1:]
    k = np.arange(1, x.shape[1])
    shift = np.abs(cs[:, :-1] / k - (S - cs[:, :-1]) / (x.shape[1] - k)).max(1)
    zc = (c[:, :-1] * c[:, 1:] < 0)
    zcA = zc[:, :32].sum(1)
    zcB = zc[:, 32:].sum(1)
    sd3 = np.where(sd > 0, sd ** 3, 1.0)
    sd4 = np.where(sd > 0, sd ** 4, 1.0)
    skew = (c ** 3).mean(1) / sd3
    kurt = (c ** 4).mean(1) / sd4
    maxdev = np.abs(c).max(1) / sds[:, 0]
    denom = np.where(var > 0, var * x.shape[1], 1.0)
    ac1 = (c[:, :-1] * c[:, 1:]).sum(1) / denom
    t = np.arange(x.shape[1]) - (x.shape[1] - 1) / 2.0
    b = (c * t).sum(1) / (t * t).sum()
    slope = b * 32.0 / sds[:, 0]
    return np.stack([mu[:, 0], sd[:, 0], x.max(1) - x.min(1),
                     np.abs(d1).max(1), np.abs(d1).mean(1), d1.std(1),
                     np.abs(d2).max(1), spike, shift,
                     zc.sum(1).astype(np.float64), np.abs(zcA - zcB).astype(np.float64),
                     skew, kurt, maxdev, ac1, slope], axis=1)


def fit(Xf, y, w_pos, seed=SEED):
    mu = Xf.mean(0)
    sd = Xf.std(0)
    isd = 1.0 / np.where(sd > 0, sd, 1.0)
    Z = (Xf - mu) * isd
    n = len(y)
    sw = np.where(y == 1, w_pos, 1.0)
    rng = np.random.default_rng(seed)
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F); vw = np.zeros(F); mb = 0.0; vb = 0.0
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], sw[idx]
            p = 1.0 / (1.0 + np.exp(-(z @ w + b)))
            g = (ww * (p - yy))
            gw = (z * g[:, None]).mean(0) + L2 * w
            gb = g.mean()
            t += 1
            mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
            mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
            w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, isd, w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xf = features(X)
    cut = (len(y) * 4) // 5  # tuning split: last 20% of train.in, file order
    best_w, best_acc = GRID[0], -1.0
    for wp in GRID:
        mu, isd, w, b = fit(Xf[:cut], y[:cut], wp)
        pred = ((Xf[cut:] - mu) * isd @ w + b > 0).astype(np.int64)
        acc = float((pred == y[cut:]).mean())
        if acc > best_acc:
            best_acc, best_w = acc, wp
    mu, isd, w, b = fit(Xf, y, best_w)
    out = struct.pack("<4i", MAGIC, F, 2, 0)
    out += mu.astype("<f4").tobytes() + isd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], dtype="<f4").astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat infer: ./infer weights.bin in.rec N
 * Recomputes the 16 anomaly features per 64-byte window, standardizes with stored stats, and emits
 * class 1 iff the logistic score z > 0. Weights: int32 magic 0x46535431, F, C=2, 0; float32 mu[F],
 * isd[F], w[F], b. Output record: 4-byte LE length (1) then one class byte. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 16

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

static double f[F];

static void compute_feat(const unsigned char *xb) {
    double x[64], c[64], d1[63], d2[62];
    double mu = 0;
    for (int i = 0; i < 64; i++) { x[i] = (double)xb[i]; mu += x[i]; }
    mu /= 64.0;
    double var = 0, mn = x[0], mx = x[0];
    for (int i = 0; i < 64; i++) {
        c[i] = x[i] - mu; var += c[i] * c[i];
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    var /= 64.0;
    double sd = var > 0 ? sqrt(var) : 0.0, sds = sd > 0 ? sd : 1.0;
    for (int i = 0; i < 63; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < 62; i++) d2[i] = d1[i + 1] - d1[i];
    double md1 = 0, ad1 = 0, md2 = 0, m1 = d1[0], v1 = 0;
    for (int i = 0; i < 63; i++) {
        double a = fabs(d1[i]); if (a > md1) md1 = a; ad1 += a;
        if (d1[i] < m1) m1 = d1[i];
    }
    ad1 /= 63.0;
    for (int i = 0; i < 63; i++) { double e = d1[i] - ad1; v1 += e * e; }
    v1 /= 63.0;
    for (int i = 0; i < 62; i++) { double a = fabs(d2[i]); if (a > md2) md2 = a; }
    double spike = 0;
    for (int i = 0; i < 64; i++) {
        int a = i - 2 < 0 ? 0 : i - 2, b = i - 1 < 0 ? 0 : i - 1;
        int cc = i + 1 > 63 ? 63 : i + 1, d = i + 2 > 63 ? 63 : i + 2;
        double nm = (x[a] + x[b] + x[cc] + x[d]) / 4.0;
        double s = fabs(x[i] - nm); if (s > spike) spike = s;
    }
    double cs = 0, shift = 0;
    for (int k = 1; k < 64; k++) {
        cs += x[k - 1];
        double m = fabs(cs / k - (mu * 64.0 - cs) / (64.0 - k));
        if (m > shift) shift = m;
    }
    int zc = 0, zcA = 0, zcB = 0;
    for (int i = 0; i < 63; i++) {
        if (c[i] * c[i + 1] < 0) { zc++; if (i < 32) zcA++; else zcB++; }
    }
    double c3 = 0, c4 = 0, ac = 0, amax = 0;
    for (int i = 0; i < 64; i++) {
        c3 += c[i] * c[i] * c[i]; c4 += c[i] * c[i] * c[i] * c[i];
        if (fabs(c[i]) > amax) amax = fabs(c[i]);
        if (i < 63) ac += c[i] * c[i + 1];
    }
    c3 /= 64.0; c4 /= 64.0;
    double sd3 = sd > 0 ? sd * sd * sd : 1.0, sd4 = sd > 0 ? sd3 * sd : 1.0;
    double t = -31.5, tc = 0, tt = 0;
    for (int i = 0; i < 64; i++) { tc += t * c[i]; tt += t * t; t += 1.0; }
    double slope = (tc / tt) * 32.0 / sds;
    double dnv = var > 0 ? var * 64.0 : 1.0;
    f[0] = mu;             f[1] = sd;              f[2] = mx - mn;
    f[3] = md1;            f[4] = ad1;             f[5] = sqrt(v1);
    f[6] = md2;            f[7] = spike;           f[8] = shift;
    f[9] = (double)zc;     f[10] = (double)(zcA > zcB ? zcA - zcB : zcB - zcA);
    f[11] = c3 / sd3;      f[12] = c4 / sd4;       f[13] = amax / sds;
    f[14] = ac / dnv;      f[15] = slope;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46535431) { fprintf(stderr, "bad weights\n"); return 3; }
    int ff = hd[1], C = hd[2];
    if (ff != F || C != 2 || nw != 16 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 4), *isd = mu + F, *w = isd + F;
    float bias = w[F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        compute_feat(xi);
        double z = (double)bias;
        for (int j = 0; j < F; j++) z += (double)w[j] * (f[j] - (double)mu[j]) * (double)isd[j];
        unsigned char out = z > 0.0 ? 1 : 0;
        unsigned char rec[1] = {out};
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout); fwrite(rec, 1, 1, stdout);
    }
    return 0;
}
```