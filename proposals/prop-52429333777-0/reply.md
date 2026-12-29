```hypothesis
Family: label-resid ("robust residual features + logistic head"). Anomalies in these windows are structurally local: a spike gives one huge outlier after smoothing, a level shift gives a persistent offset between adjacent segments, a frequency change inflates first-difference energy and sign flips. So instead of learning raw-byte tables, extract 11 fixed hand-crafted features per window (mean/std, difference energy, max/mean residuals from a centered 5-tap moving average, outlier fraction, half-window mean gap, sign-change rate, max adjacent 8-sample segment mean gap, max/mean difference ratio) and train a class-balanced L2 logistic regression on them in train.py; infer.c recomputes the same features in C. This should beat label-linear because the informative statistics are 1-D and low-variance, so a few dozen parameters generalize far better than ~16k table weights from 4000 examples; near-perfect separation is plausible since all three anomaly types are large (>=6 sd) relative to the scale-2 sinusoid. If dev accuracy is not above label-linear (about 0.90 or the recorded linear score), the features miss one anomaly type and the family fails.
```

```python
"""label-resid: robust residual/segment features + class-balanced L2 logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: magic "ARF1", int32 F, then float32 mu[F], sd[F], w[F], b. infer.c recomputes features."""
import json, struct, sys
import numpy as np

SEED, ITERS, LR, L2 = 1, 400, 0.5, 1e-3
F = 11


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(V):
    n = V.shape[0]
    f = np.empty((n, F))
    f[:, 0] = V.mean(1)
    f[:, 1] = V.std(1)
    D = np.diff(V, axis=1)
    ad = np.abs(D)
    f[:, 2] = ad.mean(1)
    f[:, 3] = ad.max(1)
    S = np.zeros_like(V)
    cnt = np.zeros(V.shape[1])
    for i in range(V.shape[1]):
        lo, hi = max(0, i - 2), min(V.shape[1] - 1, i + 2)
        S[:, i] = V[:, lo:hi + 1].sum(1)
        cnt[i] = hi - lo + 1
    r = V - S / cnt
    ar = np.abs(r)
    f[:, 4] = ar.mean(1)
    f[:, 5] = ar.max(1)
    rs = r.std(1)
    f[:, 6] = (ar > 3.0 * rs[:, None]).mean(1)
    f[:, 7] = np.abs(V[:, :32].mean(1) - V[:, 32:].mean(1))
    sd = np.sign(D)
    f[:, 8] = (np.diff(sd, axis=1) != 0).mean(1)
    g = np.zeros(n)
    for i in range(8, V.shape[1] - 7):
        g = np.maximum(g, np.abs(V[:, i:i + 8].mean(1) - V[:, i - 8:i].mean(1)))
    f[:, 9] = g
    f[:, 10] = f[:, 3] / (f[:, 2] + 1e-9)
    return f


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    V = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    Fm = features(V)
    mu, sg = Fm.mean(0), Fm.std(0)
    sg[sg == 0] = 1.0
    Z = (Fm - mu) / sg
    n = len(y)
    rate = y.mean()
    sw = np.where(y == 1, 0.5 / rate, 0.5 / (1.0 - rate))
    w = np.zeros(F)
    b = 0.0
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = (p - y) * sw
        gw = Z.T @ e / n + L2 * w
        gb = e.mean()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<4si", b"ARF1", F)
    for a in (mu, sg, w):
        out += a.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid: ./infer weights.bin in.rec N — recomputes the 11 residual features and applies
 * the stored standardized logistic head. Weights: "ARF1", int32 F, float32 mu[F], sd[F], w[F], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 11

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void features(const unsigned char *xb, double *f) {
    double v[64], d[63], sd[63], r[64];
    double mean = 0, m2 = 0;
    for (int i = 0; i < 64; i++) { v[i] = xb[i] * (8.0 / 255.0) - 4.0; mean += v[i]; }
    mean /= 64.0;
    for (int i = 0; i < 64; i++) m2 += (v[i] - mean) * (v[i] - mean);
    double std = sqrt(m2 / 64.0);
    for (int i = 0; i < 63; i++) {
        d[i] = v[i + 1] - v[i];
        sd[i] = d[i] > 0 ? 1.0 : (d[i] < 0 ? -1.0 : 0.0);
    }
    double md = 0, maxd = 0, mr = 0, maxr = 0, rs2 = 0;
    for (int i = 0; i < 64; i++) {
        int lo = i - 2 < 0 ? 0 : i - 2, hi = i + 2 > 63 ? 63 : i + 2;
        double s = 0;
        for (int j = lo; j <= hi; j++) s += v[j];
        r[i] = v[i] - s / (hi - lo + 1);
        double a = fabs(r[i]);
        mr += a; if (a > maxr) maxr = a;
        rs2 += r[i] * r[i];
    }
    for (int i = 0; i < 63; i++) {
        double a = fabs(d[i]);
        md += a; if (a > maxd) maxd = a;
    }
    md /= 63.0; mr /= 64.0;
    double rstd = sqrt(rs2 / 64.0);
    int outliers = 0, flips = 0;
    for (int i = 0; i < 64; i++) if (fabs(r[i]) > 3.0 * rstd) outliers++;
    for (int i = 0; i < 62; i++) if (sd[i] != sd[i + 1]) flips++;
    double m1 = 0, m2h = 0, gap = 0;
    for (int i = 0; i < 32; i++) { m1 += v[i]; m2h += v[i + 32]; }
    m1 /= 32.0; m2h /= 32.0;
    for (int i = 8; i <= 56; i++) {
        double a = 0, b = 0;
        for (int j = i - 8; j < i; j++) a += v[j];
        for (int j = i; j < i + 8; j++) b += v[j];
        double g = fabs(b / 8.0 - a / 8.0);
        if (g > gap) gap = g;
    }
    f[0] = mean; f[1] = std; f[2] = md; f[3] = maxd; f[4] = mr; f[5] = maxr;
    f[6] = outliers / 64.0; f[7] = fabs(m1 - m2h); f[8] = flips / 63.0;
    f[9] = gap; f[10] = maxd / (md + 1e-9);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    long need = 8 + 4L * (3 * NF + 1);
    if (nw < need || memcmp(wb, "ARF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F;
    memcpy(&F, wb + 4, 4);
    if (F != NF) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sg = mu + F, *w = sg + F;
    float b;
    memcpy(&b, w + F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        features(x + pos + 4, f);
        pos += 4 + k;
        double z = b;
        for (int j = 0; j < NF; j++) z += w[j] * (float)((f[j] - mu[j]) / sg[j]);
        unsigned char cls = z > 0.0 ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, cls};
        fwrite(rec, 1, 5, stdout);
    }
    return 0;
}
```