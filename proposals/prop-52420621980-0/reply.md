```hypothesis
Family: label-featlog — hand-crafted signal features + L2 logistic regression, designed for this anomaly generator.
Idea: all three anomaly types have compact statistical signatures a raw-pixel linear model must approximate sample-by-sample: injected spikes give extreme residuals vs a local baseline (top-2 |residual| from a centered 5-tap moving average, kurtosis); a level shift shows as a large first-half vs second-half mean gap; a frequency change raises roughness (mean/max |first difference|), zero crossings, and lowers lag-1 autocorrelation. 11 standardized features + logistic regression trained with deterministic full-batch gradient descent (no RNG, zeros init, byte-identical weights).
Expected: beats label-linear on dev accuracy because features match the injected anomaly modes exactly; cost per item is ~a few hundred flops, far below the table dot product, so it also matches-or-beats on ns/item. Falsifier: if dev accuracy is <= label-linear's, the feature set is misspecified (e.g. baseline sinusoid phase/amplitude varies more than assumed) and the family should be dropped.
```

```python
"""label-featlog: 11 hand-crafted signal features + L2 logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, zeros init)
Features (per 64-sample window, v = byte*(8/255)-4):
 top-1 and top-2 |residual| vs centered 5-tap moving average, mean|r|, std(r),
 split-half mean gap, split-half std gap, mean|first diff|, max|first diff|,
 zero crossings of (v - mean), lag-1 autocorrelation, excess kurtosis.
Weights file: int32 magic 0x46454131, int32 F, then float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

F = 11
LR, L2, STEPS = 1.0, 1e-3, 3000
MAGIC = 0x46454131


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(v):
    n = len(v)
    m = v.mean()
    base = np.empty(n)
    for i in range(n):
        lo = max(0, i - 2); hi = min(n, i + 3)
        base[i] = v[lo:hi].mean()
    r = v - base
    ar = np.sort(np.abs(r))[::-1]
    d = np.diff(v)
    half = n // 2
    zc = 0
    for i in range(n - 1):
        if (v[i] - m) * (v[i + 1] - m) < 0.0:
            zc += 1
    a = v[:-1] - m[: len(v) - 1] if False else None
    va = v[:-1] - v[:-1].mean(); vb = v[1:] - v[1:].mean()
    lag1 = float(va @ vb / (np.sqrt(va @ va * vb @ vb) or 1.0))
    var = v.var()
    kurt = float(((v - m) ** 4).mean() / (var * var) - 3.0) if var > 0 else 0.0
    return np.array([
        ar[0], ar[1], np.abs(r).mean(), r.std(),
        abs(v[half:].mean() - v[:half].mean()),
        abs(v[half:].std() - v[:half].std()),
        np.abs(d).mean(), np.abs(d).max(),
        float(zc), lag1, kurt,
    ], dtype=np.float64)


def main():
    json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    d = len(recs[0])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    X = X * (8.0 / 255.0) - 4.0
    n = X.shape[0]
    Fm = np.stack([features(X[i]) for i in range(n)])
    mu = Fm.mean(axis=0)
    sd = Fm.std(axis=0); sd[sd == 0] = 1.0
    Z = (Fm - mu) / sd
    w = np.zeros(F); b = 0.0
    for _ in range(STEPS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        gw = Z.T @ (p - y) / n + L2 * w
        gb = (p - y).mean()
        w -= LR * gw; b -= LR * gb
    out = struct.pack("<2i", MAGIC, F)
    out += np.concatenate([mu, sd, w, [b]]).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featlog infer: ./infer weights.bin in.rec N
 * Features must match train.py exactly (same formulas, double precision).
 * Weights: int32 magic 0x46454131, int32 F, float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 11
#define MAGIC 0x46454131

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

static void features(const double *v, int n, double *f) {
    double m = 0.0;
    for (int i = 0; i < n; i++) m += v[i];
    m /= n;
    double base[64];
    for (int i = 0; i < n; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 3 > n ? n : i + 3, c = hi - lo;
        double s = 0.0;
        for (int j = lo; j < hi; j++) s += v[j];
        base[i] = s / c;
    }
    double absr[64], sr = 0.0, sr2 = 0.0;
    for (int i = 0; i < n; i++) {
        absr[i] = fabs(v[i] - base[i]);
        sr += absr[i]; sr2 += absr[i] * absr[i];
    }
    for (int i = 0; i < n; i++)
        for (int j = i + 1; j < n; j++)
            if (absr[j] > absr[i]) { double t = absr[i]; absr[i] = absr[j]; absr[j] = t; }
    double dmax = 0.0, dsum = 0.0, zc = 0.0;
    for (int i = 0; i + 1 < n; i++) {
        double dd = fabs(v[i + 1] - v[i]);
        dsum += dd; if (dd > dmax) dmax = dd;
        if ((v[i] - m) * (v[i + 1] - m) < 0.0) zc += 1.0;
    }
    int half = n / 2;
    double m1 = 0.0, m2 = 0.0, s1 = 0.0, s2 = 0.0;
    for (int i = 0; i < half; i++) { m1 += v[i]; s1 += v[i] * v[i]; }
    for (int i = half; i < n; i++) { m2 += v[i]; s2 += v[i] * v[i]; }
    m1 /= half; m2 /= n - half;
    double sd1 = sqrt(s1 / half - m1 * m1), sd2 = sqrt(s2 / (n - half) - m2 * m2);
    double va = 0.0, vb = 0.0, cab = 0.0, m3 = 0.0, m4 = 0.0;
    double ma = 0.0, mb = 0.0;
    for (int i = 0; i + 1 < n; i++) { ma += v[i]; mb += v[i + 1]; }
    ma /= n - 1; mb /= n - 1;
    for (int i = 0; i + 1 < n; i++) {
        double a = v[i] - ma, b = v[i + 1] - mb;
        va += a * a; vb += b * b; cab += a * b;
    }
    double lag1 = (va > 0 && vb > 0) ? cab / sqrt(va * vb) : 0.0;
    double var = 0.0;
    for (int i = 0; i < n; i++) var += (v[i] - m) * (v[i] - m);
    var /= n;
    for (int i = 0; i < n; i++) {
        double u = v[i] - m; m4 += u * u * u * u;
    }
    m4 /= n;
    double kurt = var > 0 ? m4 / (var * var) - 3.0 : 0.0;
    double rd = sr / n, rs = sqrt(sr2 / n - rd * rd);
    f[0] = absr[0]; f[1] = absr[1]; f[2] = rd; f[3] = rs;
    f[4] = fabs(m2 - m1); f[5] = fabs(sd2 - sd1);
    f[6] = dsum / (n - 1); f[7] = dmax;
    f[8] = zc; f[9] = lag1; f[10] = kurt;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != (MAGIC & 255) || wb[1] != (MAGIC >> 8 & 255) ||
        wb[2] != (MAGIC >> 16 & 255) || wb[3] != (MAGIC >> 24 & 255)) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int fN = wb[4] | wb[5] << 8 | wb[6] << 16 | (int)wb[7] << 24;
    if (fN != F || nw != 8 + 4L * (3 * F + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *fw = (const float *)(wb + 8);
    const float *mu = fw, *sd = fw + F, *w = fw + 2 * F;
    double bias = fw[3 * F];
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        for (int j = 0; j < 64; j++) v[j] = xi[j] * (8.0 / 255.0) - 4.0;
        features(v, 64, f);
        double s = bias;
        for (int j = 0; j < F; j++) s += (double)w[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```