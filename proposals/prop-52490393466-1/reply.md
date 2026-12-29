```hypothesis
Family: label-dsp — a hand-crafted DSP feature extractor + logistic regression, for the anomaly task.
The three anomaly types are exactly what simple spectral/temporal statistics detect: a single spike
shows up as a huge one-step difference and a large second-difference residual; a level shift shows
as a large jump between adjacent smoothed 8-sample block means; a frequency change shows as elevated
difference std and more large first differences relative to a smooth sinusoid. A linear model on 8
such features should separate the 10% anomalous windows far better than 64 per-byte z-scores fed to
a linear table (label-linear), because the anomalies are defined by temporal structure, not by which
sample positions are unusual. Cost per item is tiny (one pass over 64 bytes, ~10 float ops/sample),
so it should also beat label-linear on ns/item. Falsifier: if dev accuracy of label-dsp does not
exceed the label-linear baseline (and majority 0.895), the temporal features do not capture the
injected anomaly types and the family should be dropped.
```

```python
"""label-dsp: hand-crafted temporal features + L2 logistic regression for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Features (on y = byte/255*8-4): mean, std, max |second-difference residual|, max |first diff|,
max |adjacent 8-block mean difference|, std of first differences, fraction |diff|>1.2,
|mean(y[32:])-mean(y[:32])|. Standardized, full-batch GD, L2. No hidden units.
Weights: int32 magic 0x53504441, nf, d; float32 mu[nf], isd[nf], w[nf], b."""
import json, struct, sys

import numpy as np

NF = 8
STEPS, LR, L2 = 3000, 0.5, 0.01


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(xb):
    y = xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    d = np.diff(y)
    f0 = y.mean()
    f1 = y.std()
    if len(y) > 2:
        f2 = np.abs(y[1:-1] - 0.5 * (y[:-2] + y[2:])).max()
    else:
        f2 = 0.0
    f3 = np.abs(d).max()
    c = np.concatenate([[0.0], np.cumsum(y)])
    bm = (c[8:] - c[:-8]) / 8.0
    f4 = np.abs(np.diff(bm)).max()
    f5 = d.std()
    f6 = (np.abs(d) > 1.2).mean()
    f7 = abs(y[32:].mean() - y[:32].mean())
    return np.array([f0, f1, f2, f3, f4, f5, f6, f7])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = np.stack([feats(x) for x in X])
    mu = F.mean(axis=0)
    sd = F.std(axis=0); sd[sd < 1e-12] = 1.0
    isd = 1.0 / sd
    Z = (F - mu) * isd
    n = len(Z)
    w = np.zeros(NF); b = 0.0
    for _ in range(STEPS):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        w -= LR * gw
        b -= LR * gb
    out = struct.pack("<2i", 0x53504441, NF)
    out += np.concatenate([mu, isd, w, [b]]).astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-dsp: temporal features + logistic threshold for the anomaly task.
 * ./infer weights.bin in.rec N ; weights: magic 0x53504441, nf, d, then float64 mu[nf], isd[nf], w[nf], b. */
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

static void put_rec(FILE *f, unsigned char c) {
    unsigned char h[4] = {1, 0, 0, 0};
    fwrite(h, 1, 4, f); fputc(c, f);
}

#define MAXF 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x44 || wb[2] != 0x53 || wb[3] != 0x50) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int nf = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (nf < 1 || nf > MAXF || nw != 8 + (long)nf * 3 * 8 + 8) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 8);
    const double *isd = mu + nf, *w = isd + nf, bp = *(w + nf);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[4096];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos+1] << 8 | x[pos+2] << 16 | (uint32_t)x[pos+3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes\n", i, k); return 3; }
        int n = (int)k;
        for (int j = 0; j < n; j++) y[j] = r[j] * (8.0 / 255.0) - 4.0;
        double f[MAXF];
        int fi = 0;
        double s = 0.0; for (int j = 0; j < n; j++) s += y[j];
        f[fi++] = s / n;                                    /* mean */
        double v = 0.0; for (int j = 0; j < n; j++) { double t = y[j] - f[0]; v += t * t; }
        f[fi++] = v / n;                                    /* variance (std) */
        double m2 = 0.0;
        for (int j = 1; j + 1 < n; j++) {
            double a = y[j] - 0.5 * (y[j-1] + y[j+1]);
            if (a < 0) a = -a; if (a > m2) m2 = a;
        }
        f[fi++] = m2;                                       /* max |2nd-diff residual| */
        double m1 = 0.0;
        for (int j = 0; j + 1 < n; j++) {
            double a = y[j+1] - y[j]; if (a < 0) a = -a; if (a > m1) m1 = a;
        }
        f[fi++] = m1;                                       /* max |first diff| */
        double bm[4096]; double cs = 0.0;
        for (int j = 0; j < n; j++) { bm[j] = cs; cs += y[j]; }
        double m4 = 0.0;
        for (int s0 = 0; s0 + 16 <= n; s0++) {
            double a = ((cs - bm[s0+8]) - (bm[s0+8] - bm[s0])) / 8.0;
            if (a < 0) a = -a; if (a > m4) m4 = a;
        }
        f[fi++] = m4;                                       /* max adjacent 8-block mean diff */
        double ds = 0.0, dv = 0.0; int nd = n - 1;
        for (int j = 0; j + 1 < n; j++) ds += y[j+1] - y[j];
        double dm = ds / nd;
        for (int j = 0; j + 1 < n; j++) { double t = y[j+1] - y[j] - dm; dv += t * t; }
        f[fi++] = dv / nd;                                  /* diff variance */
        int cnt = 0;
        for (int j = 0; j + 1 < n; j++) { double a = y[j+1] - y[j]; if (a < 0) a = -a; if (a > 1.2) cnt++; }
        f[fi++] = (double)cnt / nd;                         /* frac |diff|>1.2 */
        double h1 = 0.0, h2 = 0.0;
        for (int j = 0; j < n / 2; j++) h1 += y[j];
        for (int j = n / 2; j < n; j++) h2 += y[j];
        double a = h2 / (n - n / 2) - h1 / (n / 2); if (a < 0) a = -a;
        f[fi++] = a;                                        /* |half-mean diff| */
        double z = bp;
        for (int j = 0; j < nf; j++) z += w[j] * ((f[j] - mu[j]) * isd[j]);
        put_rec(stdout, z > 0.0 ? 1 : 0);
    }
    return 0;
}
```