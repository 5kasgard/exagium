```hypothesis
Family: "anofeat-lr" — a fixed set of 15 hand-crafted signal-statistic features (mean, std, diff/second-diff maxima and means, half-window mean-shift scan, Fourier amplitudes at k=1..4, residual std after removing the first 3 harmonics, z-extreme, max deviation from a 5-tap moving average, range) fed to an L2-regularised logistic regression trained by deterministic Newton/IRLS with class weighting. The three injected anomaly types map directly onto these statistics: spikes onto d2/zmax/ma5-residual, level shifts onto the mean-shift scan, frequency changes onto the harmonic-amplitude ratio and residual std. Inference is ~15 feature passes over 64 bytes plus a dot product, far cheaper than the 493k-instr feat-mlp front point, and should land near the 0.98 feature-model front. If dev accuracy stays at or below label-linear's level (≈0.96–0.97), the hand-crafted features are not capturing the anomaly types and the family fails.
```
```python
"""anofeat-lr: hand-crafted anomaly features + L2 logistic regression (Newton/IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Weights: int32 magic 0x314F4E41, int32 nf=15; float32 mu[nf], sd[nf], w[nf], b, thr.
infer computes the same 15 features in double, z-scores, and thresholds the score."""
import json, struct, sys

import numpy as np

NF = 15
LAM, ITERS = 1e-2, 25


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n = x.shape[0]
    f = np.empty((n, NF))
    d1 = np.abs(np.diff(x, axis=1))
    d2 = np.abs(np.diff(x, 2, axis=1))
    f[:, 0] = x.mean(1)
    f[:, 1] = x.std(1)
    f[:, 2] = d1.max(1)
    f[:, 3] = d1.mean(1)
    f[:, 4] = d2.max(1)
    f[:, 5] = d2.mean(1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, 63]
    sm = np.zeros(n)
    for s in range(8, 57, 4):
        sm = np.maximum(sm, np.abs(cs[:, s - 1] / s - (tot - cs[:, s - 1]) / (64 - s)))
    f[:, 6] = sm
    t = np.arange(64)
    ab = {}
    for k in range(1, 5):
        sn = np.sin(2 * np.pi * k * t / 64)
        cn = np.cos(2 * np.pi * k * t / 64)
        a, b = x @ sn, x @ cn
        ab[k] = (a, b)
        f[:, 5 + k] = np.sqrt(a * a + b * b) / 32.0
    r = x.copy()
    for k in range(1, 4):
        a, b = ab[k]
        sn = np.sin(2 * np.pi * k * t / 64)
        cn = np.cos(2 * np.pi * k * t / 64)
        r -= (np.outer(a, sn) + np.outer(b, cn)) / 32.0
    f[:, 11] = r.std(1)
    f[:, 12] = np.abs(x - x.mean(1, keepdims=True)).max(1) / np.maximum(f[:, 1], 1e-12)
    pad = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    win = np.lib.stride_tricks.sliding_window_view(pad, 5, axis=1).mean(axis=-1)
    f[:, 13] = np.abs(x - win).max(1)
    f[:, 14] = x.max(1) - x.min(1)
    return f


def fit(Xf, y):
    mu = Xf.mean(0)
    sd = Xf.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (Xf - mu) / sd
    Zb = np.concatenate([Z, np.ones((len(Z), 1))], axis=1)
    npos = max(int(y.sum()), 1)
    sw = np.where(y == 1, (len(y) - npos) / npos, 1.0)
    sw = sw * len(y) / sw.sum()
    beta = np.zeros(Zb.shape[1])
    eye = np.eye(Zb.shape[1])
    for _ in range(ITERS):
        s = Zb @ beta
        p = 1.0 / (1.0 + np.exp(-np.clip(s, -30, 30)))
        g = Zb.T @ (sw * (p - y)) + LAM * beta
        H = (Zb * (sw * p * (1 - p))[:, None]).T @ Zb + LAM * eye
        step = np.linalg.solve(H, g)
        beta -= step
        if np.max(np.abs(step)) < 1e-8:
            break
    return mu, sd, beta


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    nt = n - n // 5  # tuning split: last 20%, file order
    mu, sd, beta = fit(feats(X[:nt]), y[:nt])
    Zt = np.concatenate([(feats(X[nt:]) - mu) / sd, np.ones((n - nt, 1))], axis=1)
    sc = Zt @ beta
    best_thr, best_acc = -5.0, -1.0
    for thr in np.arange(-5.0, 5.001, 0.05):
        acc = float(((sc > thr).astype(np.int64) == y[nt:]).mean())
        if acc > best_acc:
            best_acc, best_thr = acc, float(thr)
    mu, sd, beta = fit(feats(X), y)  # final fit on all of train
    out = struct.pack("<2i", 0x314F4E41, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += beta[:-1].astype("<f4").tobytes()
    out += struct.pack("<2f", float(beta[-1]), best_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-lr: ./infer weights.bin in.rec N — 15 hand-crafted features + linear score.
 * Weights: int32 magic 0x314F4E41, int32 nf; float32 mu[nf], sd[nf], w[nf], b, thr. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 15
#define PI 3.14159265358979323846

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

static void features(const unsigned char *bytes, double *f) {
    double x[64];
    for (int i = 0; i < 64; i++) x[i] = bytes[i] / 255.0 * 8.0 - 4.0;
    double mean = 0.0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double var = 0.0;
    for (int i = 0; i < 64; i++) var += (x[i] - mean) * (x[i] - mean);
    var /= 64.0;
    double sd = sqrt(var);
    f[0] = mean; f[1] = sd;
    double m1 = 0.0, s1 = 0.0, m2 = 0.0, s2 = 0.0;
    for (int i = 1; i < 64; i++) {
        double d = fabs(x[i] - x[i - 1]);
        if (d > m1) m1 = d; s1 += d;
        if (i >= 2) {
            double e = fabs(x[i] - 2.0 * x[i - 1] + x[i - 2]);
            if (e > m2) m2 = e; s2 += e;
        }
    }
    f[2] = m1; f[3] = s1 / 63.0; f[4] = m2; f[5] = s2 / 62.0;
    double pre[64]; pre[0] = x[0];
    for (int i = 1; i < 64; i++) pre[i] = pre[i - 1] + x[i];
    double sm = 0.0;
    for (int s = 8; s <= 56; s += 4) {
        double a = pre[s - 1] / s, b = (pre[63] - pre[s - 1]) / (64.0 - s);
        if (fabs(a - b) > sm) sm = fabs(a - b);
    }
    f[6] = sm;
    double a[5], b[5];
    double resid[64];
    for (int i = 0; i < 64; i++) resid[i] = x[i];
    for (int k = 1; k <= 4; k++) {
        a[k] = b[k] = 0.0;
        for (int i = 0; i < 64; i++) {
            double sn = sin(2.0 * PI * k * i / 64.0), cn = cos(2.0 * PI * k * i / 64.0);
            a[k] += x[i] * sn; b[k] += x[i] * cn;
        }
        f[5 + k] = sqrt(a[k] * a[k] + b[k] * b[k]) / 32.0;
        if (k <= 3) for (int i = 0; i < 64; i++)
            resid[i] -= (a[k] * sin(2.0 * PI * k * i / 64.0) + b[k] * cos(2.0 * PI * k * i / 64.0)) / 32.0;
    }
    double rv = 0.0;
    for (int i = 0; i < 64; i++) rv += resid[i] * resid[i];
    f[11] = sqrt(rv / 64.0);
    double zmax = 0.0;
    for (int i = 0; i < 64; i++) {
        double z = fabs(x[i] - mean) / (sd > 1e-12 ? sd : 1e-12);
        if (z > zmax) zmax = z;
    }
    f[12] = zmax;
    double mw = 0.0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > 63 ? 63 : i + 2;
        double m = 0.0;
        for (int j = lo; j <= hi; j++) m += x[j];
        m /= (double)(hi - lo + 1);
        if (fabs(x[i] - m) > mw) mw = fabs(x[i] - m);
    }
    f[13] = mw;
    double mn = x[0], mx = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
    }
    f[14] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *w = slurp(argv[1], &nw);
    int32_t magic, nf;
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, w, 4); memcpy(&nf, w + 4, 4);
    if (magic != 0x314F4E41 || nf != NF || nw != 8 + 4L * (3 * nf + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(w + 8), *sd = mu + nf, *wt = sd + nf;
    float bi, thr;
    memcpy(&bi, wt + nf, 4); memcpy(&thr, wt + nf + 1, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double f[NF], score = (double)bi;
        features(r, f);
        for (int j = 0; j < NF; j++) {
            double z = (f[j] - (double)mu[j]) / ((double)sd[j] > 1e-12 ? (double)sd[j] : 1e-12);
            score += (double)wt[j] * z;
        }
        unsigned char out = score > (double)thr ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```