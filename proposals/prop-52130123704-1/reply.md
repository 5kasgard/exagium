```hypothesis
Family: label-anofeat-lin — robust statistical anomaly features + balanced logistic regression, exported as a plain linear scorer (MAGIC_ANF1). Windows are decoded to floats, then reduced to 15 fixed statistics chosen for the three injected anomaly types: moving-window residual maxima and kurtosis-ish spread (spikes), max block-mean jump and block-mean deviations (level shifts), and lag/diff autocorrelation and slope (frequency changes). The features are standardized on the training set, clipped at ±10, and a class-weighted logistic regression (full-batch Adam, fixed seed, deterministic) is fit; infer.c recomputes the features in C and applies a single dot product, so per-item cost is a few hundred instructions — far below label-linear's table walk — while capturing exactly the structure this generator injects. Unlike the 196 tried families, none shipped this exact hand-crafted statistic set with a balanced linear head. If dev accuracy does not beat label-linear (~0.96) or the majority floor, the feature set misses the generator's anomaly modes and the family fails.
```
```python
"""label-anofeat-lin: robust anomaly statistics + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Weights: int32 magic 0x31464E41, int32 F=15, float32 mu[F], sd[F], W[F], b."""
import json, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

F = 15
SEED = 1
STEPS, LR, L2, CLIP = 4000, 0.2, 1e-3, 10.0


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(x):
    """x: (n,64) float64 decoded samples -> (n,15) features."""
    n = x.shape[0]
    f = np.empty((n, F))
    mean = x.mean(1)
    std = x.std(1)
    var = std * std
    f[:, 0] = mean
    f[:, 1] = std
    # residuals vs moving mean of 8 (window i-4..i+3), i=4..59
    w = sliding_window_view(x, 8, axis=1)          # (n,57,8), start k -> center k+4
    r = x[:, 4:60] - w.mean(-1)
    ar = np.abs(r)
    s = np.sort(ar, axis=1)
    f[:, 2] = s[:, -1]
    f[:, 3] = s[:, -2]
    mr2 = (r * r).mean(1)
    f[:, 4] = mr2
    # first differences
    d1 = np.diff(x, axis=1)
    f[:, 5] = np.abs(d1).max(1)
    f[:, 6] = np.abs(d1).mean(1)
    # block-of-8 means
    bm = x.reshape(n, 8, 8).mean(2)
    f[:, 7] = np.abs(np.diff(bm, axis=1)).max(1)
    f[:, 8] = bm.max(1) - mean
    f[:, 9] = mean - bm.min(1)
    # two-step differences vs variance (high-frequency energy ratio)
    d2 = x[:, 2:] - x[:, :-2]
    f[:, 10] = (d2 * d2).mean(1) / (var + 1e-9)
    # lag-1 autocorrelation
    f[:, 11] = ((x[:, :-1] - mean[:, None]) * (x[:, 1:] - mean[:, None])).mean(1) / (var + 1e-9)
    # lag-1 autocorrelation of the differenced series
    dd = d1 - d1.mean(1, keepdims=True)
    f[:, 12] = (dd[:, :-1] * dd[:, 1:]).mean(1) / (d1.var(1) + 1e-9)
    # linear slope scaled to full window
    t = np.arange(64, dtype=np.float64)
    tc = t - t.mean()
    f[:, 13] = ((x - mean[:, None]) * tc).sum(1) / (tc * tc).sum() * 63.0
    f[:, 14] = x.max(1) - x.min(1)
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    x = (X.astype(np.float64) - 127.5) * (8.0 / 255.0)
    f = features(x)
    mu = f.mean(0)
    sd = f.std(0)
    sd[sd < 1e-9] = 1.0
    Z = np.clip((f - mu) / sd, -CLIP, CLIP)
    n = len(y)
    pos = y > 0.5
    wp = 0.5 * n / max(pos.sum(), 1)
    wn = 0.5 * n / max((~pos).sum(), 1)
    sw = np.where(pos, wp, wn)
    W = np.zeros(F)
    b = 0.0
    mW = np.zeros(F)
    vW = np.zeros(F)
    mb = vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ W + b)))
        g = (p - y) * sw
        gW = Z.T @ g / n + L2 * W
        gb = g.mean()
        mW = 0.9 * mW + 0.1 * gW
        vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x31464E41, F)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat-lin: ./infer weights.bin in.rec N
 * 15 robust anomaly statistics per 64-byte window, single linear score.
 * Weights: int32 magic 0x31464E41, int32 F, float32 mu[F], sd[F], W[F], b. */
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

#define F 15
#define D 64

static void features(const unsigned char *b, double *f) {
    double x[D];
    for (int i = 0; i < D; i++) x[i] = ((double)b[i] - 127.5) * (8.0 / 255.0);
    double mean = 0.0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    double var = 0.0;
    for (int i = 0; i < D; i++) { double d = x[i] - mean; var += d * d; }
    var /= D;
    double sd = sqrt(var);
    f[0] = mean; f[1] = sd;
    /* residuals vs moving mean of 8 (i-4..i+3), i=4..59 */
    double r1max = 0.0, r2max = 0.0, mr2 = 0.0, mr4 = 0.0;
    for (int i = 4; i <= 59; i++) {
        double m = 0.0;
        for (int j = i - 4; j <= i + 3; j++) m += x[j];
        m /= 8.0;
        double r = x[i] - m, a = fabs(r);
        if (a > r1max) { r2max = r1max; r1max = a; } else if (a > r2max) r2max = a;
        mr2 += r * r; mr4 += r * r * r * r;
    }
    mr2 /= 56.0; mr4 /= 56.0;
    f[2] = r1max; f[3] = r2max; f[4] = mr2;
    /* first differences */
    double d1[D - 1], amax = 0.0, aabs = 0.0, dmean = 0.0;
    for (int i = 0; i < D - 1; i++) {
        d1[i] = x[i + 1] - x[i];
        double a = fabs(d1[i]);
        if (a > amax) amax = a;
        aabs += a; dmean += d1[i];
    }
    aabs /= D - 1; dmean /= D - 1;
    f[5] = amax; f[6] = aabs;
    /* block-of-8 means */
    double bm[8], bmmax = -1e30, bmmin = 1e30, jump = 0.0;
    for (int k = 0; k < 8; k++) {
        double m = 0.0;
        for (int j = 0; j < 8; j++) m += x[k * 8 + j];
        m /= 8.0;
        bm[k] = m;
        if (m > bmmax) bmmax = m;
        if (m < bmmin) bmmin = m;
        if (k > 0) { double jf = fabs(bm[k] - bm[k - 1]); if (jf > jump) jump = jf; }
    }
    f[7] = jump; f[8] = bmmax - mean; f[9] = mean - bmmin;
    /* two-step difference energy vs variance */
    double d2s = 0.0;
    for (int i = 0; i < D - 2; i++) { double d = x[i + 2] - x[i]; d2s += d * d; }
    d2s /= D - 2;
    f[10] = d2s / (var + 1e-9);
    /* lag-1 autocorrelation */
    double ac = 0.0;
    for (int i = 0; i < D - 1; i++) ac += (x[i] - mean) * (x[i + 1] - mean);
    ac /= D - 1;
    f[11] = ac / (var + 1e-9);
    /* lag-1 autocorrelation of differenced series */
    double dv = 0.0, dac = 0.0;
    for (int i = 0; i < D - 1; i++) { double d = d1[i] - dmean; dv += d * d; }
    dv /= D - 1;
    for (int i = 0; i < D - 2; i++) dac += (d1[i] - dmean) * (d1[i + 1] - dmean);
    dac /= D - 2;
    f[12] = dac / (dv + 1e-9);
    /* slope over full window, scaled by 63 */
    double num = 0.0;
    for (int i = 0; i < D; i++) num += (x[i] - mean) * (double)(i - (D - 1) / 2);
    f[13] = num * 63.0 / 851712.0; /* 851712 = 64 * sum((i-31.5)^2) */
    f[14] = 0.0;
    double xmax = -1e30, xmin = 1e30;
    for (int i = 0; i < D; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    f[14] = xmax - xmin;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 8 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    int32_t magic, nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31464E41 || nf != F) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8);
    const float *sd = mu + F;
    const float *W = sd + F;
    float bias;
    memcpy(&bias, W + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *r = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double f[F], score = (double)bias;
        features(r, f);
        for (int j = 0; j < F; j++) {
            double s = (f[j] - (double)mu[j]) / ((double)sd[j] < 1e-9 ? 1.0 : (double)sd[j]);
            if (s > 10.0) s = 10.0;
            if (s < -10.0) s = -10.0;
            score += s * (double)W[j];
        }
        unsigned char out = score > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```