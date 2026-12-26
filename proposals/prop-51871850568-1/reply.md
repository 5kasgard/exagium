```hypothesis
Family: label-fourier-residual — fit each 64-sample window with its mean plus the first K=3 Fourier harmonics (exact least squares), then classify from residual-geometry features (residual std, max abs, range, max residual step, max raw step, lag-1 residual autocorrelation) with a shrunken LDA linear score. Rationale: normal windows are smooth narrowband sinusoids, so residuals after removing the low-frequency components are tiny and slowly varying; all three injected anomaly types (spike, level shift, frequency change) leave large, structured residuals that a handful of scalar features separate almost linearly. This should beat label-linear, whose per-byte tables must learn temporal shape implicitly, while running at a few hundred ns/item in C (13 dot-product features per window). Failure mode: if residual features do not separate the classes, dev accuracy will be near the majority baseline (~89.5%) or below label-linear, and the two-class LDA scores will overlap heavily on train.
```

```python
"""Fourier-residual LDA for fixed-size byte label tasks (anomaly windows).
Fit mean + first K Fourier harmonics per window (exact least squares); classify
from 13 residual-geometry features with a shrunken pooled-covariance LDA.
Deterministic (seedless closed form). Export: int32 magic 0x52455331, F, d;
float32 W[2][F], B[2] (scores in raw feature units).
python3 -s -P train.py card.json train.in train.key weights.bin"""
import json, struct, sys

import numpy as np

K = 3
MAGIC = 0x52455331
LAM = 0.1  # covariance shrinkage toward scaled identity


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    i = np.arange(d)
    ang = 2 * np.pi * np.arange(1, K + 1)[:, None] * i[None, :] / d
    cs, sn = np.cos(ang), np.sin(ang)
    mu = X.mean(axis=1)
    a = (X @ cs.T) * (2.0 / d)
    b = (X @ sn.T) * (2.0 / d)
    recon = mu[:, None] + a @ cs + b @ sn
    r = X - recon
    rd = np.diff(r, axis=1)
    xd = np.diff(X, axis=1)
    m1, m2 = r[:, :-1].mean(1), r[:, 1:].mean(1)
    cov = (r[:, :-1] * r[:, 1:]).mean(1) - m1 * m2
    s1, s2 = r[:, :-1].std(1), r[:, 1:].std(1)
    lag1 = np.where((s1 * s2) > 1e-12, cov / np.maximum(s1 * s2, 1e-12), 0.0)
    return np.column_stack([
        mu, a, b,
        r.std(1), np.abs(r).max(1), r.max(1) - r.min(1),
        np.abs(rd).max(1), np.abs(xd).max(1), lag1,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    # dequantize exactly as the card encodes: (x+4)/8*255 rounded
    X = X * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu_f, sd_f = F.mean(0), F.std(0)
    sd_f[sd_f < 1e-9] = 1.0
    Z = (F - mu_f) / sd_f
    means = np.zeros((C, F.shape[1]))
    priors = np.zeros(C)
    for c in range(C):
        Zc = Z[y == c]
        means[c] = Zc.mean(0) if len(Zc) else 0.0
        priors[c] = max(len(Zc), 1) / len(Z)
    S = np.cov(Z.T, bias=True) + 1e-9 * np.eye(F.shape[1])
    S = (1 - LAM) * S + LAM * np.trace(S) / F.shape[1] * np.eye(F.shape[1])
    P = np.linalg.inv(S)
    W = (P @ means.T).T  # discriminant: w_c . z + b_c
    B = np.log(priors) - 0.5 * np.einsum("cf,cf->c", means, W)
    # fold standardization so C scores raw features: W' = W/s, B' = B - W . mu_f/s
    Wraw = W / sd_f[None, :]
    Braw = B - (W * (mu_f / sd_f)[None, :]).sum(1)
    out = struct.pack("<3i", MAGIC, F.shape[1], d)
    out += Wraw.astype("<f4").tobytes() + Braw.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Fourier-residual LDA for label tasks: ./infer weights.bin in.rec N
 * Weight file: int32 magic 0x52455331, F (nfeat), d (bytes/record);
 * float32 W[2][F], B[2]. Score = W[c].f + B[c]; argmax, first max wins. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 3
#define NF (1 + 2 * K + 6)

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double ctab[64], stab[K][64];

static void build_tables(int d) {
    for (int i = 0; i < d; i++) ctab[i] = cos(2.0 * M_PI * i / d);
    for (int k = 0; k < K; k++)
        for (int i = 0; i < d; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / d;
            stab[k][i] = sin(a);
        }
}

/* features in fixed order matching train.py, in place */
static void compute_features(const unsigned char *xi, int d, double *f) {
    double x[512];
    if (d > 512) { fprintf(stderr, "record too long\n"); exit(3); }
    for (int i = 0; i < d; i++) x[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double mu = 0.0;
    for (int i = 0; i < d; i++) mu += x[i];
    mu /= d;
    for (int k = 0; k < K; k++) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < d; i++) {
            double c = cos(2.0 * M_PI * (k + 1) * i / d);
            a += x[i] * c; b += x[i] * stab[k][i];
        }
        f[1 + 2 * k] = a * (2.0 / d);
        f[2 + 2 * k] = b * (2.0 / d);
    }
    f[0] = mu;
    double r[512];
    for (int i = 0; i < d; i++) {
        double rec = mu;
        for (int k = 0; k < K; k++)
            rec += f[1 + 2 * k] * cos(2.0 * M_PI * (k + 1) * i / d)
                 + f[2 + 2 * k] * stab[k][i];
        r[i] = x[i] - rec;
    }
    double m = 0.0, m2 = 0.0, mx = 0.0, mn = 0.0;
    for (int i = 0; i < d; i++) {
        m += r[i]; m2 += r[i] * r[i];
        if (r[i] > mx) mx = r[i];
        if (r[i] < mn) mn = r[i];
    }
    m /= d; m2 /= d;
    double var = m2 - m * m; if (var < 0) var = 0;
    f[7] = sqrt(var);
    f[8] = fabs(r[0]); for (int i = 1; i < d; i++) if (fabs(r[i]) > f[8]) f[8] = fabs(r[i]);
    f[9] = mx - mn;
    double rd = 0.0;
    for (int i = 1; i < d; i++) { double v = fabs(r[i] - r[i - 1]); if (v > rd) rd = v; }
    f[10] = rd;
    double xdm = 0.0;
    for (int i = 1; i < d; i++) { double v = fabs(x[i] - x[i - 1]); if (v > xdm) xdm = v; }
    f[11] = xdm;
    double m1 = 0.0, m1b = 0.0, c12 = 0.0, s1 = 0.0, s2 = 0.0;
    int n1 = d - 1;
    for (int i = 0; i < n1; i++) { m1 += r[i]; m1b += r[i + 1]; }
    m1 /= n1; m1b /= n1;
    for (int i = 0; i < n1; i++) {
        c12 += (r[i] - m1) * (r[i + 1] - m1b);
        s1 += (r[i] - m1) * (r[i] - m1);
        s2 += (r[i + 1] - m1b) * (r[i + 1] - m1b);
    }
    double den = sqrt(s1 * s2);
    f[12] = den > 1e-12 ? c12 / den : 0.0;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x45 || wb[3] != 0x52) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    int32_t d = wb[8] | wb[9] << 8 | wb[10] << 16 | (int32_t)wb[11] << 24;
    if (F != NF || d < 2 || nw != 12 + 4L * 2 * F + 4L * 2) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 12);
    const float *B = (const float *)(wb + 12 + 4L * 2 * F);
    build_tables(d);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); exit(3); }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); exit(3); }
        const unsigned char *xi = x + pos + 4; pos += 4 + k;
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        compute_features(xi, d, f);
        double sc[2];
        for (int c = 0; c < 2; c++) {
            double s = B[c];
            for (int j = 0; j < F; j++) s += (double)W[(long)c * F + j] * f[j];
            sc[c] = s;
        }
        unsigned char best = 0;
        if (sc[1] > sc[0]) best = 1;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```