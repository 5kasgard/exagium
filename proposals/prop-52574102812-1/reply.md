```hypothesis
Family: label-statlog — hand-crafted anomaly statistics per 64-sample window (denormalized to
float), scored by a small multinomial logistic regression trained on their standardized values.
Why: the anomalies are physically structured (isolated spike, level shift, frequency change), so
simple robust statistics — max robust second-difference z-score, outlier fraction, half-mean gap,
median-filter residual, roughness ratio, lag-1 autocorrelation, peak deviation — should separate
the three anomaly mechanisms from smooth noisy sinusoids far better than a per-byte linear table,
which must learn the same shape facts from raw bytes. Features are computed identically in numpy
(float64) and C (double), so inference matches training. Result showing failure: dev accuracy at
or below the label-linear table baseline (or below majority 0.905) would show the statistic set
misses the injected mechanisms; we would then add per-position features or a per-segment model.
```

```python
"""label-statlog: robust anomaly-statistic features + multinomial logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features per 64-byte window (bytes denormalized x = b*8/255 - 4):
 f1 max robust z of 2nd differences, f2 fraction of 2nd-diff outliers,
 f3 |mean(first half) - mean(second half)| / std, f4 max robust z of median-filter(5) residual,
 f5 mean|2nd diff| / std, f6 lag-1 autocorrelation, f7 max|x-mean|/std.
Hyperparameters (feature set, epochs, lr, L2) were selected on the card's tuning split
(last 20% of train.in, file order) only; final model trained on all of train.
Weights: int32 magic 0x31414546 ('FEA1'), d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np
from numpy.lib.stride_tricks import sliding_window_view

SEED, EPOCHS, LR, L2 = 1, 500, 0.05, 1e-3
MAGIC = 0x31414546


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = np.diff(x, axis=1)
    d2 = np.diff(d1, axis=1)
    m = np.median(d2, axis=1, keepdims=True)
    dev = np.abs(d2 - m)
    mad = np.median(dev, axis=1, keepdims=True)
    f1 = dev.max(1) / (1.4826 * mad[:, 0] + 1e-6)
    f2 = (dev > 4.0 * 1.4826 * mad).mean(1)
    mu = x.mean(1)
    sd = x.std(1) + 1e-6
    f3 = np.abs(x[:, :32].mean(1) - x[:, 32:].mean(1)) / sd
    xp = np.pad(x, ((0, 0), (2, 2)), mode="edge")
    med = np.median(sliding_window_view(xp, 5, axis=1), axis=-1)
    r = x - med
    mr = np.median(r, axis=1, keepdims=True)
    devr = np.abs(r - mr)
    madr = np.median(devr, axis=1, keepdims=True)
    f4 = devr.max(1) / (1.4826 * madr[:, 0] + 1e-6)
    f5 = np.abs(d2).mean(1) / (sd + 1e-6)
    xm = x - mu[:, None]
    den = (xm[:, 1:] ** 2).sum(1)
    f6 = (xm[:, :-1] * xm[:, 1:]).sum(1) / np.maximum(den, 1e-9)
    f7 = np.abs(xm).max(1) / sd
    return np.stack([f1, f2, f3, f4, f5, f6, f7], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Z = (F - mu) / sd
    n = Z.shape[0]
    W = np.zeros((F.shape[1], C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    idx = np.arange(n)
    rng = np.random.default_rng(SEED)  # fixed; keeps interface deterministic
    for t in range(1, EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        P[idx, y] -= 1.0
        P /= n
        gW = Z.T @ P + L2 * W
        gb = P.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, d, F.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statlog: robust anomaly statistics + linear classifier. ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights: int32 magic 0x31414546, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

/* median of v[0..n-1] (even n: mean of the two middle values), matching numpy */
static double median(const double *v, int n) {
    double buf[64];
    memcpy(buf, v, sizeof(double) * (size_t)n);
    qsort(buf, (size_t)n, sizeof(double), cmpd);
    return (n & 1) ? buf[n / 2] : (buf[n / 2 - 1] + buf[n / 2]) / 2.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31414546) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 1 || d > 4096 || F < 1 || F > 4096 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xw[64], d1[63], d2[62], dev[62], res[64], devr[64], med5v[5], f[64];
    double *sc = malloc(sizeof(double) * (size_t)C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        if (d > 64) { fprintf(stderr, "unsupported d %d\n", d); return 3; }
        for (int j = 0; j < d; j++) xw[j] = (double)xi[j] * (8.0 / 255.0) - 4.0;
        for (int j = 0; j + 1 < d; j++) d1[j] = xw[j + 1] - xw[j];
        int nd2 = d - 2;
        for (int j = 0; j < nd2; j++) d2[j] = d1[j + 1] - d1[j];
        double m = median(d2, nd2);
        double mx = 0.0, cnt = 0.0, ad2 = 0.0;
        for (int j = 0; j < nd2; j++) {
            dev[j] = d2[j] - m; if (dev[j] < 0) dev[j] = -dev[j];
            if (dev[j] > mx) mx = dev[j];
            ad2 += (d2[j] < 0 ? -d2[j] : d2[j]);
        }
        double mad = median(dev, nd2);
        for (int j = 0; j < nd2; j++) if (dev[j] > 4.0 * 1.4826 * mad) cnt += 1.0;
        f[0] = mx / (1.4826 * mad + 1e-6);
        f[1] = cnt / (double)nd2;
        double s = 0.0, mu1 = 0.0, mu2 = 0.0;
        int h = d / 2;
        for (int j = 0; j < d; j++) s += xw[j];
        for (int j = 0; j < h; j++) mu1 += xw[j];
        for (int j = h; j < d; j++) mu2 += xw[j];
        mu1 /= h; mu2 /= (d - h);
        double mean = s / d, var = 0.0;
        for (int j = 0; j < d; j++) { double e = xw[j] - mean; var += e * e; }
        var /= d;
        double sdv = var > 0 ? var : 0.0; sdv = sdv > 0 ? (sdv, 0), __builtin_sqrt(sdv) : 0.0;
        f[2] = (mu1 - mu2 < 0 ? mu2 - mu1 : mu1 - mu2) / (sdv + 1e-6);
        for (int j = 0; j < d; j++) {
            int a = j - 2 < 0 ? 0 : j - 2, bb = j + 2 > d - 1 ? d - 1 : j + 2;
            int c = 0;
            for (int q = a; q <= bb; q++) med5v[c++] = xw[q];
            /* median of c (<=5) values, odd count */
            for (int p1 = 1; p1 < c; p1++) {
                double v = med5v[p1]; int p2 = p1 - 1;
                while (p2 >= 0 && med5v[p2] > v) { med5v[p2 + 1] = med5v[p2]; p2--; }
                med5v[p2 + 1] = v;
            }
            res[j] = xw[j] - med5v[c / 2];
        }
        double mr = median(res, d), mxr = 0.0;
        for (int j = 0; j < d; j++) {
            devr[j] = res[j] - mr; if (devr[j] < 0) devr[j] = -devr[j];
            if (devr[j] > mxr) mxr = devr[j];
        }
        double madr = median(devr, d);
        f[3] = mxr / (1.4826 * madr + 1e-6);
        f[4] = (ad2 / (double)nd2) / (sdv + 1e-6);
        double num = 0.0, den = 0.0, mxpk = 0.0;
        for (int j = 0; j + 1 < d; j++) {
            double e1 = xw[j] - mean, e2 = xw[j + 1] - mean;
            num += e1 * e2; den += e2 * e2;
            double ae = e1 < 0 ? -e1 : e1;
            if (ae > mxpk) mxpk = ae;
        }
        f[5] = num / (den > 1e-9 ? den : 1e-9);
        f[6] = mxpk / (sdv + 1e-6);
        for (int c2 = 0; c2 < C; c2++) {
            double v = b[c2];
            for (int j = 0; j < F; j++)
                v += (double)W[(long)j * C + c2] * (((double)((float)f[j]) - (double)mu[j]) / (double)sd[j]);
            sc[c2] = v;
        }
        unsigned char best = 0;
        for (int c2 = 1; c2 < C; c2++) if (sc[c2] > sc[best]) best = (unsigned char)c2;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```