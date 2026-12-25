```hypothesis
Family: label-resid-linear — a "residual forecaster + linear head" for fixed-length ordinal windows.
Idea: anomaly windows are normal noisy sinusoids with a localized corruption (spike, level shift, or frequency
change). Fit a small harmonic basis (constant + cos/sin at 1,2,3 cycles over the 64 samples) to each window by
least squares, robustly refit after dropping |residual| > 3*rms points, then score simple residual statistics:
max |r|, mean |r|, second-half vs first-half residual rms (frequency change), max |diff r|, half-mean shift
(level shift), max |diff x|. Train a plain logistic regression on these 6 z-scored features. This should beat
label-linear because the features match the three injected anomaly mechanisms directly instead of asking a
per-byte lookup table to learn waveform structure from scratch. Export is tiny (27 floats), so infer cost per
item is a 64x7 fit plus arithmetic — comparable to or below the table model's 64*W accumulation. Disconfirming
result: dev accuracy at or below the label-linear baseline would show the residual statistics do not separate
the injected anomalies better than raw byte tables.
```

```python
"""label-resid-linear: robust harmonic-residual features + logistic head for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Per window: least-squares fit of basis [1, cos/sin 2*pi*f*i/64, f=1..3], robust refit dropping |r|>3*rms,
6 residual features, z-scored on train, full-batch Adam logistic regression, L2 1e-3.
Weights: int32 magic 0x4C535241, int32 NF, float32 mu[NF], sd[NF], w[NF], b."""
import json, math, struct, sys

import numpy as np

NF, SEED = 6, 1
ITERS, LR, L2 = 4000, 0.02, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    cols = [np.ones(d)]
    for f in (1, 2, 3):
        cols.append(np.cos(2 * np.pi * f * t / d))
        cols.append(np.sin(2 * np.pi * f * t / d))
    B = np.stack(cols, axis=1)                      # (d, 7)
    BTB = B.T @ B
    x = X.astype(np.float64)
    coef = np.linalg.solve(BTB, B.T @ x.T)          # (7, n)
    fit = (B @ coef).T
    r = x - fit
    coef2 = coef.copy()
    for i in range(n):
        m = np.abs(r[i]) <= 3.0 * math.sqrt((r[i] ** 2).mean() + 1e-12)
        if not m.all() and m.sum() >= 8:
            Bm = B[m]
            coef2[:, i] = np.linalg.solve(Bm.T @ Bm + 1e-9 * np.eye(7), Bm.T @ x[i, m])
    r = x - (B @ coef2).T
    dx = np.diff(x, axis=1)
    dr = np.diff(r, axis=1)
    F = np.stack([
        np.abs(r).max(1),
        np.abs(r).mean(1),
        np.sqrt((r[:, 32:] ** 2).mean(1)) - np.sqrt((r[:, :32] ** 2).mean(1)),
        np.abs(dr).max(1),
        np.abs(r[:, :32].mean(1) - r[:, 32:].mean(1)),
        np.abs(dx).max(1),
    ], axis=1)
    return F


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0); sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float64)
    Zb = np.concatenate([Z, np.ones((n, 1))], axis=1)
    w = np.zeros(NF + 1)
    m = np.zeros(NF + 1); v = np.zeros(NF + 1)
    P = np.zeros(NF + 1); P[NF] = 0.0               # no L2 on bias
    for t in range(1, ITERS + 1):
        s = Zb @ w
        p = 1.0 / (1.0 + np.exp(-s))
        g = Zb.T @ (p - y) / n + L2 * P
        m = 0.9 * m + 0.1 * g
        v = 0.999 * v + 0.001 * g * g
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", 0x4C535241, NF)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w[:NF].astype("<f4").tobytes() + struct.pack("<f", float(w[NF]))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resid-linear: ./infer weights.bin in.rec N
 * Replicates train.py's robust harmonic fit + 6 residual features, z-scores, logistic score.
 * Weights: int32 magic 0x4C535241, int32 NF, float32 mu[NF], sd[NF], w[NF], b. Output: 1 byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 6
#define KB 7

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

static int solve7(double A[KB][KB], double b[KB], double out[KB]) {
    for (int i = 0; i < KB; i++) {
        int p = i;
        for (int k = i + 1; k < KB; k++) if (fabs(A[k][i]) > fabs(A[p][i])) p = k;
        if (fabs(A[p][i]) < 1e-12) return -1;
        if (p != i) {
            for (int j = i; j < KB; j++) { double t = A[i][j]; A[i][j] = A[p][j]; A[p][j] = t; }
            double t = b[i]; b[i] = b[p]; b[p] = t;
        }
        for (int k = i + 1; k < KB; k++) {
            double fct = A[k][i] / A[i][i];
            for (int j = i; j < KB; j++) A[k][j] -= fct * A[i][j];
            b[k] -= fct * b[i];
        }
    }
    for (int i = KB - 1; i >= 0; i--) {
        double s = b[i];
        for (int j = i + 1; j < KB; j++) s -= A[i][j] * out[j];
        out[i] = s / A[i][i];
    }
    return 0;
}

static double B[D][KB];

static void feats(const unsigned char *xb, double *F) {
    double x[D], rhs[KB], c1[KB], c2[KB], r[D];
    for (int i = 0; i < D; i++) x[i] = (double)xb[i];
    for (int j = 0; j < KB; j++) {
        double s = 0;
        for (int i = 0; i < D; i++) s += B[i][j] * x[i];
        rhs[j] = s;
    }
    double A[KB][KB];
    memcpy(A, B, 0); /* placeholder */
    /* BTB is B^T B, precompute once per call from B */
    for (int a = 0; a < KB; a++)
        for (int b2 = a; b2 < KB; b2++) {
            double s = 0;
            for (int i = 0; i < D; i++) s += B[i][a] * B[i][b2];
            A[a][b2] = s; A[b2][a] = s;
        }
    if (solve7(A, rhs, c1) != 0) for (int j = 0; j < KB; j++) c1[j] = 0.0;
    for (int i = 0; i < D; i++) {
        double f = 0;
        for (int j = 0; j < KB; j++) f += B[i][j] * c1[j];
        r[i] = x[i] - f;
    }
    double ss = 0;
    int nm = 0, mask[D];
    for (int i = 0; i < D; i++) { ss += r[i] * r[i]; }
    double rms = sqrt(ss / D + 1e-12);
    for (int i = 0; i < D; i++) { mask[i] = fabs(r[i]) <= 3.0 * rms; if (mask[i]) nm++; }
    if (nm < D && nm >= 8) {
        double A2[KB][KB], rhs2[KB];
        for (int a = 0; a < KB; a++) {
            rhs2[a] = 0;
            for (int b2 = a; b2 < KB; b2++) {
                double s = 0;
                for (int i = 0; i < D; i++) if (mask[i]) s += B[i][a] * B[i][b2];
                A2[a][b2] = s; A2[b2][a] = s;
            }
            for (int i = 0; i < D; i++) if (mask[i]) rhs2[a] += B[i][a] * x[i];
            A2[a][a] += 1e-9;
        }
        if (solve7(A2, rhs2, c2) == 0)
            for (int i = 0; i < D; i++) {
                double f = 0;
                for (int j = 0; j < KB; j++) f += B[i][j] * c2[j];
                r[i] = x[i] - f;
            }
    }
    double amax = 0, amean = 0, e1 = 0, e2 = 0, m1 = 0, m2 = 0, drmax = 0, dxmax = 0;
    for (int i = 0; i < D; i++) {
        double a = fabs(r[i]);
        if (a > amax) amax = a;
        amean += a;
        if (i < 32) { e1 += r[i] * r[i]; m1 += r[i]; }
        else { e2 += r[i] * r[i]; m2 += r[i]; }
        if (i > 0) {
            double d = fabs(r[i] - r[i - 1]);
            if (d > drmax) drmax = d;
            double dx = fabs(x[i] - x[i - 1]);
            if (dx > dxmax) dxmax = dx;
        }
    }
    F[0] = amax;
    F[1] = amean / D;
    F[2] = sqrt(e2 / 32.0) - sqrt(e1 / 32.0);
    F[3] = drmax;
    F[4] = fabs(m1 / 32.0 - m2 / 32.0);
    F[5] = dxmax;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x41 || wb[1] != 0x52 || wb[2] != 0x53 || wb[3] != 0x4C) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t nf;
    memcpy(&nf, wb + 4, 4);
    if (nf != NF || nw != 8 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *sd = mu + NF, *w = sd + NF;
    float bf; memcpy(&bf, wb + 8 + 4L * 3 * NF, 4);
    double b = bf;
    for (int i = 0; i < D; i++) {
        double t = 2.0 * M_PI * (double)i / D;
        B[i][0] = 1.0;
        for (int f = 1; f <= 3; f++) {
            B[i][2 * f - 1] = cos(t * f);
            B[i][2 * f] = sin(t * f);
        }
    }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double F[NF], s = b;
        feats(xi, F);
        for (int j = 0; j < NF; j++) s += (double)w[j] * ((F[j] - (double)mu[j]) / (double)sd[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        unsigned char h[4] = {1, 0, 0, 0};
        fwrite(h, 1, 4, stdout);
        fwrite(&out, 1, 1, stdout);
    }
    return 0;
}
```