```hypothesis
Family "label-anom-fourier": a feature-space linear detector for the anomaly task. Instead of raw byte
lookup tables (label-linear), each window is decoded to doubles, projected onto truncated Fourier
bases (K=1 and K=K2), and 10 physically-motivated features are computed: max/RMS of the two residuals,
max residual jump, second-half minus first-half mean (level shift), max first/second difference of the
raw signal, signal std, and a relative-residual ratio (frequency change). A deterministic full-batch
logistic regression on z-scored features is trained; the K2 (4/8/16) and decision threshold are tuned
on the last 20% of train.in only, then refit on all of train. The Fourier projection matrices are
stored in weights.bin so C recomputes features identically. Injected spikes and level shifts are
large in these features, so a linear separator on them should beat raw-byte logistic regression;
frequency changes are captured by residual energy. If dev accuracy is not above label-linear
(>= ~0.90), the features are not separating the anomaly types and the family fails.
```

```python
"""label-anom-fourier: Fourier-residual feature detector for fixed-length anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, single thread)
Features are computed from the decoded signal (x/255*8-4): residuals after projecting onto truncated
Fourier bases (K=1 and K=K2), max/RMS of residuals, max residual jump, half-mean difference, max
first/second difference, std, and a residual/total energy ratio. Logistic regression (full-batch Adam,
float64, no RNG at fit time) on z-scored features. K2 in {4,8,16} and the decision threshold are
tuned on the last 20% of train.in (file order); final fit uses all of train.
weights.bin: int32 magic 0x414C5431, d, K2, nf; float64 M1[3][d], M2[(2*K2+1)][d], mu[nf], sd[nf],
w[nf], b, logit_thr."""
import os
for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import json, math, struct, sys

import numpy as np

MAGIC = 0x414C5431
K2_GRID = (4, 8, 16)
ITERS, LR, L2W = 4000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def design(d, K):
    j = np.arange(d, dtype=np.float64)
    cols = [np.ones(d)]
    for m in range(1, K + 1):
        cols.append(np.sin(2.0 * np.pi * m * j / d))
        cols.append(np.cos(2.0 * np.pi * m * j / d))
    return np.stack(cols, axis=1)  # (d, 2K+1)


def features(v, A1, M1, A2, M2):
    c1 = v @ M1.T
    r1 = v - c1 @ A1.T
    c2 = v @ M2.T
    r2 = v - c2 @ A2.T
    d = v.shape[1]
    h = d // 2
    dv = np.diff(v, axis=1)
    d2 = v[:, 2:] - 2.0 * v[:, 1:-1] + v[:, :-2]
    f = [
        np.abs(r1).max(axis=1),
        np.sqrt((r1 * r1).mean(axis=1)),
        np.abs(r2).max(axis=1),
        np.sqrt((r2 * r2).mean(axis=1)),
        np.abs(np.diff(r2, axis=1)).max(axis=1),
        v[:, h:].mean(axis=1) - v[:, :h].mean(axis=1),
        np.abs(dv).max(axis=1),
        np.abs(d2).max(axis=1),
        v.std(axis=1),
        np.sqrt((r1 * r1).mean(axis=1)) / (v.std(axis=1) + 1e-6),
    ]
    return np.stack(f, axis=1)


def fit_logistic(F, y):
    n, k = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    w = np.zeros(k)
    b = 0.0
    mw = np.zeros(k); vw = np.zeros(k); mb = 0.0; vb = 0.0
    for t in range(1, ITERS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = p - y
        gw = Z.T @ g / n + L2W * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        cw = 1.0 - 0.9 ** t; cvw = 1.0 - 0.999 ** t
        w -= LR * (mw / cw) / (np.sqrt(vw / cvw) + 1e-8)
        b -= LR * (mb / cw) / (np.sqrt(vb / cvw) + 1e-8)
    return w, b, mu, sd


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = X.shape[0]
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0

    A1 = design(d, 1)
    M1 = np.linalg.pinv(A1)  # (3, d): least-squares projection, stored in weights

    n_tr = n * 4 // 5
    y_tr, y_tu = y[:n_tr], y[n_tr:]
    best = None  # (acc, -K2, -abs(thr-0.5), K2, thr)
    thr_grid = [round(0.05 * i, 2) for i in range(1, 20)]
    for K2 in K2_GRID:
        A2 = design(d, K2)
        M2 = np.linalg.pinv(A2)
        F = features(v, A1, M1, A2, M2)
        w, b, mu, sd = fit_logistic(F[:n_tr], y_tr)
        s = (F[n_tr:] - mu) / sd @ w + b
        for thr in thr_grid:
            pred = (s >= math.log(thr / (1.0 - thr))).astype(np.float64)
            acc = float((pred == y_tu).mean())
            key = (acc, -K2, -abs(thr - 0.5))
            if best is None or key > best[0]:
                best = (key, K2, thr)
    _, K2, thr = best

    A2 = design(d, K2)
    M2 = np.linalg.pinv(A2)
    F = features(v, A1, M1, A2, M2)
    w, b, mu, sd = fit_logistic(F, y)
    logit_thr = math.log(thr / (1.0 - thr))

    out = struct.pack("<4i", MAGIC, d, K2, F.shape[1])
    out += M1.astype("<f8").tobytes()
    out += M2.astype("<f8").tobytes()
    out += mu.astype("<f8").tobytes()
    out += sd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes()
    out += struct.pack("<dd", b, logit_thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anom-fourier inference: ./infer weights.bin in.rec N
 * Recomputes the Fourier-residual features in double and applies the stored linear model.
 * Weights format (see train.py): int32 magic,d,K2,nf; float64 M1[3][d], M2[(2*K2+1)][d],
 * mu[nf], sd[nf], w[nf], b, logit_thr. Output: one byte per record, the predicted label. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

static double A1_val(int k, int j, int d) {
    if (k == 0) return 1.0;
    if (k == 1) return sin(2.0 * M_PI * j / d);
    return cos(2.0 * M_PI * j / d);
}

static double A2_val(int k, int j, int d) {
    if (k == 0) return 1.0;
    if (k % 2 == 1) return sin(2.0 * M_PI * ((k + 1) / 2) * j / d);
    return cos(2.0 * M_PI * (k / 2) * j / d);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, d, K2, nf;
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&K2, wb + 8, 4); memcpy(&nf, wb + 12, 4);
    if (magic != 0x414C5431 || d < 4 || K2 < 1 || K2 > 31 || nf != 10) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    long rows = 2L * K2 + 1;
    long need = 16 + 8 * (3L * d + rows * d + 3L * nf + 2);
    if (nw != need) { fprintf(stderr, "bad weights size\n"); return 3; }
    double *M1 = malloc(sizeof(double) * 3 * d);
    double *M2 = malloc(sizeof(double) * rows * d);
    double *mu = malloc(sizeof(double) * nf);
    double *sd = malloc(sizeof(double) * nf);
    double *w  = malloc(sizeof(double) * nf);
    double b, logit_thr;
    memcpy(M1, wb + 16, sizeof(double) * 3 * d);
    memcpy(M2, wb + 16 + 8 * 3 * d, sizeof(double) * rows * d);
    memcpy(mu, wb + 16 + 8 * (3 * d + rows * d), sizeof(double) * nf);
    memcpy(sd, wb + 16 + 8 * (3 * d + rows * d + nf), sizeof(double) * nf);
    memcpy(w,  wb + 16 + 8 * (3 * d + rows * d + 2 * nf), sizeof(double) * nf);
    memcpy(&b, wb + 16 + 8 * (3 * d + rows * d + 3 * nf), 8);
    memcpy(&logit_thr, wb + 16 + 8 * (3 * d + rows * d + 3 * nf + 1), 8);

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *v  = malloc(sizeof(double) * d);
    double *r1 = malloc(sizeof(double) * d);
    double *r2 = malloc(sizeof(double) * d);
    double *c1 = malloc(sizeof(double) * 3);
    double *c2 = malloc(sizeof(double) * rows);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) v[j] = xi[j] / 255.0 * 8.0 - 4.0;
        for (int a = 0; a < 3; a++) {
            double s = 0.0;
            for (int j = 0; j < d; j++) s += M1[(long)a * d + j] * v[j];
            c1[a] = s;
        }
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int a = 0; a < 3; a++) s += c1[a] * A1_val(a, j, d);
            r1[j] = v[j] - s;
        }
        for (int a = 0; a < rows; a++) {
            double s = 0.0;
            for (int j = 0; j < d; j++) s += M2[(long)a * d + j] * v[j];
            c2[a] = s;
        }
        for (int j = 0; j < d; j++) {
            double s = 0.0;
            for (int a = 0; a < rows; a++) s += c2[a] * A2_val(a, j, d);
            r2[j] = v[j] - s;
        }
        double f[10];
        double m1 = 0.0, e1 = 0.0;
        for (int j = 0; j < d; j++) { double a = fabs(r1[j]); if (a > m1) m1 = a; e1 += r1[j] * r1[j]; }
        f[0] = m1; f[1] = sqrt(e1 / d);
        double m2 = 0.0, e2 = 0.0, md = 0.0;
        for (int j = 0; j < d; j++) {
            double a = fabs(r2[j]); if (a > m2) m2 = a; e2 += r2[j] * r2[j];
            if (j > 0) { double dd = fabs(r2[j] - r2[j - 1]); if (dd > md) md = dd; }
        }
        f[2] = m2; f[3] = sqrt(e2 / d); f[4] = md;
        double s1 = 0.0, s2 = 0.0, mv = 0.0, e5 = 0.0, e6 = 0.0;
        int h = d / 2;
        for (int j = 0; j < h; j++) s1 += v[j];
        for (int j = h; j < d; j++) s2 += v[j];
        f[5] = s2 / (d - h) - s1 / h;
        for (int j = 1; j < d; j++) { double a = fabs(v[j] - v[j - 1]); if (a > mv) mv = a; }
        f[6] = mv;
        double m3 = 0.0, mean = 0.0;
        for (int j = 0; j < d; j++) mean += v[j];
        mean /= d;
        for (int j = 1; j < d - 1; j++) {
            double a = fabs(v[j + 1] - 2.0 * v[j] + v[j - 1]);
            if (a > m3) m3 = a;
        }
        f[7] = m3;
        for (int j = 0; j < d; j++) e5 += (v[j] - mean) * (v[j] - mean);
        double sdv = sqrt(e5 / d);
        f[8] = sdv;
        f[9] = f[1] / (sdv + 1e-6);
        double score = b;
        for (int q = 0; q < nf; q++) score += w[q] * (f[q] - mu[q]) / sd[q];
        unsigned char out = score > logit_thr ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```