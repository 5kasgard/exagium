```hypothesis
Family: label-anofeat — logistic regression on deterministic, hand-crafted anomaly features of the 64-byte window (instead of raw byte tables).
Why: the injected anomalies are physically simple — a spike shows up as an extreme first difference, a level shift as a jump between half-window means, a frequency change as a drop in lag-1 autocorrelation in one half. A ~20-dim feature vector of diff stats, half-window means, per-half autocorrelations and outlier fractions gives a linearly separable view that raw-byte linear models must learn from scratch, so it should beat label-linear's accuracy at far lower inference cost (O(d) adds of one scalar per feature vs 64x256 table lookups).
Settings (features, lr, L2) are fixed a priori on general grounds; nothing is tuned on dev/test — only train data is read.
Failure mode: if dev accuracy of the feature logistic is <= label-linear's, the sinusoid structure is not captured by these stats and the family should be dropped.
```

```python
"""label-anofeat: logistic regression on hand-crafted anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG, single process)
Features per window: mean, std, first-diff mean/std/max|.|, mean|second diff|, frac |x-mu|>2.5sd,
4 half-window means, their range, lag-1 autocorr overall and per half, its range, mean|d2|/std.
Weights format: int32 magic 0x414E4F31, int32 F, float32 mu[F], sd[F], W[F], b."""
import json, struct, sys

import numpy as np

F_MAGIC = 0x414E4F31
LR, STEPS, L2 = 0.3, 4000, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def lag1(seg):
    """seg: (n, L) -> lag-1 autocorrelation per row, 0 where undefined."""
    a, b = seg[:, :-1], seg[:, 1:]
    n = seg.shape[1] - 1
    sa, sb = a.sum(1), b.sum(1)
    num = n * (a * b).sum(1) - sa * sb
    da = n * (a * a).sum(1) - sa * sa
    db = n * (b * b).sum(1) - sb * sb
    den = np.sqrt(np.maximum(da, 0) * np.maximum(db, 0))
    return np.where(den > 1e-12, num / np.where(den > 1e-12, den, 1.0), 0.0)


def feats(X):
    X = X.astype(np.float64)
    n, d = X.shape
    mu = X.mean(1)
    sd = X.std(1)
    sds = np.where(sd > 1e-12, sd, 1.0)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, 2, axis=1)
    frac = (np.abs(X - mu[:, None]) > 2.5 * sds[:, None]).mean(1)
    hm = X.reshape(n, 4, d // 4).mean(2)
    r1h = lag1(X.reshape(n, 4, d // 4))
    r1 = lag1(X)
    cols = [mu, sd, d1.mean(1), d1.std(1), np.abs(d1).max(1), np.abs(d2).mean(1), frac,
            hm[:, 0], hm[:, 1], hm[:, 2], hm[:, 3], hm.max(1) - hm.min(1),
            r1, r1h[:, 0], r1h[:, 1], r1h[:, 2], r1h[:, 3], r1h.max(1) - r1h.min(1),
            np.abs(d2).mean(1) / sds]
    return np.nan_to_num(np.stack(cols, axis=1))


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    n = F.shape[0]
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 1e-12, sd, 1.0)
    Z = (F - mu) / sd
    p = y.mean()
    wp = 0.5 / max(p, 1e-6)
    wn = 0.5 / max(1.0 - p, 1e-6)
    w = np.where(y > 0.5, wp, wn)
    W = np.zeros(Z.shape[1])
    b = 0.0
    for _ in range(STEPS):
        s = Z @ W + b
        # stable sigmoid
        e = np.exp(-np.abs(s))
        pr = np.where(s >= 0, 1.0 / (1.0 + e), e / (1.0 + e))
        g = (pr - y) * w
        gW = (Z.T @ g) / n + L2 * W
        gb = g.mean()
        W -= LR * gW
        b -= LR * gb
    out = struct.pack("<2i", F_MAGIC, Z.shape[1])
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Replicates the train.py features in double, z-scores, single logistic score; output byte = score > 0.
 * Weights: int32 magic 0x414E4F31, int32 F, float32 mu[F], sd[F], W[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define HALF 16
#define NF 19

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static double lag1(const double *v, int L) {
    int n = L - 1;
    double sa = 0, sb = 0, sab = 0, saa = 0, sbb = 0;
    for (int i = 0; i < n; i++) {
        sa += v[i]; sb += v[i + 1];
        sab += v[i] * v[i + 1]; saa += v[i] * v[i]; sbb += v[i + 1] * v[i + 1];
    }
    double num = (double)n * sab - sa * sb;
    double da = (double)n * saa - sa * sa, db = (double)n * sbb - sb * sb;
    double den = sqrt(da > 0 ? da : 0) * sqrt(db > 0 ? db : 0);
    return den > 1e-12 ? num / den : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4);
    if (magic != 0x414E4F31 || F != NF || nw != 8 + 4L * (3 * F + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8), *sd = mu + F, *W = sd + F;
    float bf; memcpy(&bf, W + F, 4); double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[D], f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        pos += 4;
        double s = 0, ss = 0;
        for (int j = 0; j < D; j++) { v[j] = x[pos + j]; s += v[j]; }
        s /= D;
        for (int j = 0; j < D; j++) ss += (v[j] - s) * (v[j] - s);
        double sdv = sqrt(ss / D);
        double sdg = sdv > 1e-12 ? sdv : 1.0;
        double d1m = 0, d1s = 0, d1mx = 0, d2a = 0;
        for (int j = 0; j < D - 1; j++) {
            double dd = v[j + 1] - v[j];
            d1m += dd; d1s += dd * dd;
            if (fabs(dd) > d1mx) d1mx = fabs(dd);
        }
        d1m /= D - 1; d1s = sqrt(d1s / (D - 1) - d1m * d1m);
        for (int j = 0; j < D - 2; j++) d2a += fabs(v[j + 2] - 2 * v[j + 1] + v[j]);
        d2a /= D - 2;
        int frac = 0;
        for (int j = 0; j < D; j++) if (fabs(v[j] - s) > 2.5 * sdg) frac++;
        double hm[4];
        for (int h = 0; h < 4; h++) {
            double t = 0;
            for (int j = 0; j < HALF; j++) t += v[h * HALF + j];
            hm[h] = t / HALF;
        }
        double hmn = hm[0], hmx = hm[0];
        for (int h = 1; h < 4; h++) { if (hm[h] < hmn) hmn = hm[h]; if (hm[h] > hmx) hmx = hm[h]; }
        double r1 = lag1(v, D), r1h[4];
        for (int h = 0; h < 4; h++) r1h[h] = lag1(v + h * HALF, HALF);
        double r1n = r1h[0], r1x = r1h[0];
        for (int h = 1; h < 4; h++) { if (r1h[h] < r1n) r1n = r1h[h]; if (r1h[h] > r1x) r1x = r1h[h]; }
        f[0] = s; f[1] = sdv; f[2] = d1m; f[3] = d1s; f[4] = d1mx; f[5] = d2a;
        f[6] = (double)frac / D;
        for (int h = 0; h < 4; h++) f[7 + h] = hm[h];
        f[11] = hmx - hmn;
        f[12] = r1;
        for (int h = 0; h < 4; h++) f[13 + h] = r1h[h];
        f[17] = r1x - r1n;
        f[18] = d2a / sdg;
        double sc = b;
        for (int j = 0; j < NF; j++) sc += (double)W[j] * ((f[j] - (double)mu[j]) / (double)sd[j]);
        pos += D;
        unsigned char out = sc > 0.0 ? 1 : 0;
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```