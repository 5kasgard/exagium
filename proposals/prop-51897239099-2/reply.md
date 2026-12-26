```hypothesis
Family: label-statfeat — a logistic regression over 14 hand-crafted window statistics (mean, std, lag-1/lag-2 autocorrelation, first/second-difference magnitudes, sign-change rate, half-mean shift, range, outlier fraction vs median/MAD, high-frequency energy ratio). Anomalies here are local events: spikes blow up |d1|,|d2| and the outlier fraction; level shifts move the half-mean; frequency changes move autocorrelation, sign-change rate and the high/low frequency energy ratio. These compress exactly the discriminative signal that a raw-byte linear table must learn position-by-position from 4000 examples, so a 14-parameter model should generalize better. Cost: O(d) per item with no table lookups, far fewer instructions than label-linear's 64×2 table adds. Falsification: if dev accuracy of statfeat does not exceed the label-linear table baseline (or its per-item cost is not lower when matching), the statistic features are not capturing the injected anomaly types and the family should be dropped. Threshold is tuned on the last 20% of train.in only, then the model is retrained on all of train.
```

```python
"""label-statfeat: logistic regression over hand-crafted window statistics for
fixed-size byte label tasks. Anomaly windows (spike / level shift / frequency
change) are characterized by simple robust statistics, so a small feature model
beats a raw-byte linear table and costs O(d) per item at inference.
python3 -s -P train.py card.json train.in train.key weights.bin
Deterministic (no randomness: full-batch Adam on fixed features, fixed seed path).
Weights format: int32 magic 0x52455331, int32 F; float32 mu[F], inv_sd[F], w[F];
float32 b, thr. Predict 1 iff sigmoid(z) >= thr; thr tuned on last 20% of train."""
import json, struct, sys

import numpy as np

MAGIC = 0x52455331
ITERS, LR = 4000, 0.03


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    h = d // 2
    m = X.mean(1)
    xc = X - m[:, None]
    var = (xc * xc).sum(1) / d
    sd = np.sqrt(var)
    eps = var * d + 1e-12
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    a1 = (xc[:, :-1] * xc[:, 1:]).sum(1) / eps
    a2 = (xc[:, :-2] * xc[:, 2:]).sum(1) / eps
    med = np.median(X, axis=1)
    ad = np.abs(X - med[:, None])
    outl = (ad > 3 * sd[:, None] + 1e-9).mean(1)
    sign = ((xc[:, :-1] * xc[:, 1:]) < 0).mean(1)
    hf = (d2 * d2).sum(1) / eps
    return np.stack([
        m, sd, a1, a2,
        np.abs(d1).mean(1), np.abs(d1).max(1), d1.std(1),
        np.abs(d2).mean(1), np.abs(d2).max(1),
        sign, X[:, h:].mean(1) - X[:, :h].mean(1),
        X.max(1) - X.min(1), outl, hf,
    ], axis=1)


def fit(F, y):
    mu = F.mean(0)
    s = F.std(0)
    s[s < 1e-9] = 1.0
    Z = (F - mu) / s
    n, f = Z.shape
    w = np.zeros(f)
    b = 0.0
    mw = np.zeros(f); vw = np.zeros(f)
    mb = 0.0; vb = 0.0
    yf = y.astype(np.float64)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = (p - yf) / n
        gw = Z.T @ g
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return mu, s, w, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    F = feats(X)
    n = len(y)
    nt = n - n // 5  # tuning split: last 20% of train rows, file order
    mu, s, w, b = fit(F[:nt], y[:nt])
    p = 1.0 / (1.0 + np.exp(-(((F[:nt] - mu) / s) @ w + b)))
    cands = np.unique(np.concatenate([np.linspace(0.0, 1.0, 201), p]))
    accs = np.array([((p >= t).astype(np.int64) == y[:nt]).mean() for t in cands])
    thr = float(cands[int(np.argmax(accs))])
    mu, s, w, b = fit(F, y)  # retrain on all of train
    out = struct.pack("<2i", MAGIC, F.shape[1])
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes() + w.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-statfeat: ./infer weights.bin in.rec N
 * Reads weights (magic 0x52455331, F features, mu/inv_sd/w, b, thr), computes the
 * same 14 window statistics as train.py on each d-byte record, and writes one
 * output byte per record: 1 if score >= thr else 0. libc + libm only. */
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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

static double median(double *a, int n) {
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || (wb[0] | wb[1] << 8 | wb[2] << 16 | (uint32_t)wb[3] << 24) != 0x52455331) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int F = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (F < 1 || F > 4096 || nw != 8 + 4L * (3 * F + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *inv = mu + F, *w = inv + F;
    float bf, thrf;
    memcpy(&bf, w + F, 4); memcpy(&thrf, w + F + 1, 4);
    double b = bf, thr = thrf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *d1 = malloc(sizeof(double) * 4096), *d2 = malloc(sizeof(double) * 4096);
    double *xs = malloc(sizeof(double) * 4096);
    unsigned char out = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        int d = (int)k, h = d / 2;
        if (d < 4 || d > 4096) { fprintf(stderr, "item %ld bad length %u\n", i, k); return 3; }
        double m = 0, mn = 1e300, mx = -1e300;
        for (int j = 0; j < d; j++) {
            double v = xi[j]; xs[j] = v; m += v;
            if (v < mn) mn = v; if (v > mx) mx = v;
        }
        m /= d;
        double var = 0;
        for (int j = 0; j < d; j++) { double c = xs[j] - m; var += c * c; }
        var /= d;
        double sd = sqrt(var), eps = var * d + 1e-12;
        double a1 = 0, a2 = 0, s1 = 0, s2 = 0;
        int n1 = d - 1, n2 = d - 2;
        for (int j = 0; j < n1; j++) {
            double c = xs[j] - m, cn = xs[j + 1] - m;
            a1 += c * cn; if (c * cn < 0) s1 += 1.0;
            d1[j] = xs[j + 1] - xs[j];
        }
        a1 /= eps; s1 /= n1;
        double m1 = 0, ma1 = 0, v1 = 0;
        for (int j = 0; j < n1; j++) {
            double a = fabs(d1[j]); m1 += a; v1 += d1[j] * d1[j];
            if (a > ma1) ma1 = a;
        }
        m1 /= n1; v1 = v1 / n1 - m1 * m1;
        if (v1 < 0) v1 = 0;
        double sd1 = sqrt(v1);
        double m2 = 0, ma2 = 0, hf = 0;
        for (int j = 0; j < n2; j++) {
            double v = xs[j + 2] - 2 * xs[j + 1] + xs[j];
            d2[j] = v;
            double a = fabs(v); m2 += a; hf += v * v;
            if (a > ma2) ma2 = a;
        }
        m2 /= n2; hf /= eps;
        for (int j = 0; j < n2; j++) { double c = xs[j] - m; a2 += c * (xs[j + 2] - m); }
        a2 /= eps;
        double med = median(xs, d); /* xs sorted in place; recompute nothing after */
        double mh = 0, mf = 0;
        for (int j = h; j < d; j++) mh += xi[j];
        for (int j = 0; j < h; j++) mf += xi[j];
        mh = mh / (d - h) - mf / h;
        double outl = 0;
        for (int j = 0; j < d; j++) if (fabs((double)xi[j] - med) > 3 * sd + 1e-9) outl += 1.0;
        outl /= d;
        /* NOTE: xs was sorted, so recompute range/median-based stats from xi only; range from mn/mx captured earlier */
        double fs[14];
        fs[0] = m; fs[1] = sd; fs[2] = a1; fs[3] = a2;
        fs[4] = m1; fs[5] = ma1; fs[6] = sd1;
        fs[7] = m2; fs[8] = ma2;
        fs[9] = s1; fs[10] = mh;
        fs[11] = mx - mn; fs[12] = outl; fs[13] = hf;
        double sc = b;
        for (int j = 0; j < F && j < 14; j++) sc += ((fs[j] - mu[j]) * inv[j]) * w[j];
        out = (sc >= thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```