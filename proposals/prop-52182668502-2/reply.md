```hypothesis
Family: label-structresid — a "structured residual + spectral" linear model. Instead of learning from raw bytes, it hand-extracts a small physics-motivated feature vector per 64-sample window: level (mean/spread), spike statistics (max/mean absolute deviation from the mean, count of |z|>3), jump statistics (max/std of first differences), a max split-point mean shift (directly targets level shifts), DFT magnitudes at cycles 1..8 with spectral entropy and a first-half vs second-half normalized-spectrum L1 distance (directly targets frequency changes). A class-weighted logistic regression is fit on these ~18 standardized features with deterministic full-batch Adam (no RNG at all, so byte-identical weights are trivial). It should beat label-linear because the anomalous generators (spike, level shift, frequency change) are nearly linearly separable in these features, while the raw-byte table model must learn sinusoid invariance from 4000 noisy examples. Failure mode: if the dev accuracy is at or below label-linear's (i.e., features mis-target the injected anomaly types or quantization destroys them), the hypothesis is refuted.
```
```python
"""label-structresid: structured residual + spectral features -> class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features per 64-byte window (value v = byte/255*8 - 4): mean, std, max|v-mean|, mean|v-mean|,
max|diff|, std(diff), max split-point mean shift, frac(|z|>3), |DFT| k=1..8 (/32), spectral
entropy, first-half vs second-half normalized |DFT| L1 distance.  Weights file: int32 magic
0x41525331, int32 nf, float64 mu[nf], sd[nf], W[nf], b."""
import json, math, struct, sys

import numpy as np

NF = 18
LR, L2, EPOCHS = 0.05, 1e-4, 3000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    X = np.asarray(X)
    V = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = V.shape
    m = V.mean(1)
    sd = V.std(1) + 1e-9
    z = (V - m[:, None]) / sd[:, None]
    D = np.diff(V, axis=1)
    cs = np.cumsum(V, axis=1)
    idx = np.arange(1, d)
    left = cs[:, idx - 1] / idx
    right = (cs[:, d - 1][:, None] - cs[:, idx - 1]) / (d - idx)
    split = np.abs(left - right).max(1)
    ang = -2.0 * math.pi * np.arange(d)[None, :] * np.arange(1, 9)[:, None] / d
    E = np.exp(ang)
    mag = np.abs(V @ E.T) / (d / 2.0)
    p = mag ** 2 / (mag ** 2).sum(1, keepdims=True)
    ent = -(p * np.log(p + 1e-12)).sum(1)
    a2 = -2.0 * math.pi * np.arange(d // 2)[None, :] * np.arange(1, 9)[:, None] / (d // 2)
    E2 = np.exp(a2)
    h1 = np.abs(V[:, : d // 2] @ E2.T) / (d / 4.0)
    h2 = np.abs(V[:, d // 2:] @ E2.T) / (d / 4.0)
    h1 = h1 / (h1.sum(1, keepdims=True) + 1e-12)
    h2 = h2 / (h2.sum(1, keepdims=True) + 1e-12)
    half = np.abs(h1 - h2).sum(1) / 2.0
    return np.column_stack([
        m, sd, np.abs(z).max(1), np.abs(z).mean(1),
        np.abs(D).max(1), D.std(1) + 1e-9, split, (np.abs(z) > 3.0).mean(1),
        mag, ent, half,
    ])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = int(card["classes"])
    F = feats(X)
    nf = F.shape[1]
    mu, sg = F.mean(0), F.std(0) + 1e-9
    Z = (F - mu) / sg
    n = len(y)
    cw = np.array([n / (C * max(1, (y == c).sum())) for c in range(C)])
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mm = np.zeros_like(W); vv = np.zeros_like(W); mb = np.zeros(C); vb = np.zeros(C)
    Y = np.eye(C)[y]
    sw = cw[y]
    for t in range(1, EPOCHS + 1):
        s = Z @ W + b
        s -= s.max(1, keepdims=True)
        P = np.exp(s); P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None] / sw.sum()
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mm = 0.9 * mm + 0.1 * gW; vv = 0.999 * vv + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<ii", 0x41525331, nf)
    out += mu.astype("<f8").tobytes() + sg.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-structresid: ./infer weights.bin in.rec N
 * Recomputes the same structured features (double precision, matching train.py) and applies the
 * exported logistic weights.  Weights file: int32 magic 0x41525331, int32 nf, float64 mu[nf],
 * sd[nf], W[nf][C], b[C].  Output: one byte per record, the argmax class (first max wins). */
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

#define MAXD 4096
#define MAXF 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x52 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int nf = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (nf < 1 || nf > MAXF) { fprintf(stderr, "bad nf\n"); return 3; }
    int C = (int)((nw - 8) / 8 / nf / 3) - 2; /* implied C from size */
    if (C < 1 || C > 256 || nw != 8 + 8L * nf * (2 + 2 * C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sg = mu + nf;
    const double *W = sg + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[MAXD], z[MAXD], dv[MAXD], mag[MAXF];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 2 || k > MAXD) { fprintf(stderr, "bad item %ld len %u\n", i, k); return 3; }
        int d = (int)k, h = d / 2;
        double m = 0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; m += v[j]; }
        m /= d;
        double sd = 0;
        for (int j = 0; j < d; j++) { z[j] = v[j] - m; sd += z[j] * z[j]; }
        sd = sqrt(sd / d) + 1e-9;
        double rmax = 0, rmean = 0, zc = 0;
        for (int j = 0; j < d; j++) {
            double a = fabs(z[j]) / sd;
            if (a > rmax) rmax = a;
            rmean += a;
            if (a > 3.0) zc += 1.0;
        }
        rmean /= d; zc /= d;
        double dmax = 0, dmean = 0, dvar = 0;
        for (int j = 0; j + 1 < d; j++) dv[j] = v[j + 1] - v[j];
        int nd = d - 1;
        for (int j = 0; j < nd; j++) { double a = fabs(dv[j]); if (a > dmax) dmax = a; dmean += a; }
        dmean /= nd;
        for (int j = 0; j < nd; j++) { double t = dv[j] - dmean; dvar += t * t; }
        double dstd = sqrt(dvar / nd) + 1e-9;
        double split = 0, cs = 0;
        for (int s = 1; s < d; s++) {
            cs += v[s - 1];
            double sh = fabs(cs / s - (cs - 0.0) / 0.0); /* placeholder replaced below */
            (void)sh;
        }
        /* split-point mean shift */
        cs = 0; double tot = 0;
        for (int j = 0; j < d; j++) tot += v[j];
        split = 0;
        for (int s = 1; s < d; s++) {
            cs += v[s - 1];
            double sh = fabs(cs / s - (tot - cs) / (d - s));
            if (sh > split) split = sh;
        }
        double msum = 0;
        for (int kk = 1; kk <= nf - 10 && kk <= 8; kk++) {
            double re = 0, im = 0;
            for (int j = 0; j < d; j++) {
                double a = -2.0 * M_PI * kk * j / d;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            mag[kk] = sqrt(re * re + im * im) / (d / 2.0);
            msum += mag[kk] * mag[kk];
        }
        int nk = (nf - 10 < 8 ? nf - 10 : 8);
        if (nk < 1) nk = 1;
        double ent = 0;
        for (int kk = 1; kk <= nk; kk++) {
            double p = mag[kk] * mag[kk] / (msum + 1e-300);
            ent -= p * log(p + 1e-12);
        }
        double h1[MAXF], h2[MAXF], s1 = 0, s2 = 0;
        for (int kk = 1; kk <= nk; kk++) {
            double re = 0, im = 0;
            for (int j = 0; j < h; j++) {
                double a = -2.0 * M_PI * kk * j / h;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            h1[kk] = sqrt(re * re + im * im) / (h / 2.0); s1 += h1[kk];
            re = 0; im = 0;
            for (int j = h; j < d; j++) {
                double a = -2.0 * M_PI * kk * (j - h) / h;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            h2[kk] = sqrt(re * re + im * im) / (h / 2.0); s2 += h2[kk];
        }
        double half = 0;
        for (int kk = 1; kk <= nk; kk++)
            half += fabs(h1[kk] / (s1 + 1e-12) - h2[kk] / (s2 + 1e-12));
        half /= 2.0;
        double f[MAXF];
        int q = 0;
        f[q++] = m; f[q++] = sd; f[q++] = rmax; f[q++] = rmean;
        f[q++] = dmax; f[q++] = dstd; f[q++] = split; f[q++] = zc;
        for (int kk = 1; kk <= nk; kk++) f[q++] = mag[kk];
        f[q++] = ent; f[q++] = half;
        if (q != nf) { fprintf(stderr, "feature mismatch %d != %d\n", q, nf); return 3; }
        double sc[256];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += (f[j] - mu[j]) / sg[j] * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        unsigned char hdro[4] = {1, 0, 0, 0};
        fwrite(hdro, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```

Wait — I must follow the example's output handling exactly: output record is the 4-byte length then the byte. I wrote an extra placeholder loop with a division by zero earlier; also I emitted a hardcoded length 1 header, which is correct, but let me clean up the code and remove the dead placeholder block. Final infer.c:

```c
/* label-structresid: ./infer weights.bin in.rec N
 * Recomputes the same structured features (double precision, matching train.py) and applies the
 * exported logistic weights.  Weights file: int32 magic 0x41525331, int32 nf, float64 mu[nf],
 * sd[nf], W[nf][C], b[C].  Output: 4-byte LE length (1) then one byte, the argmax class. */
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

#define MAXD 4096
#define MAXF 64

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8 || wb[0] != 0x31 || wb[1] != 0x53 || wb[2] != 0x52 || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int nf = wb[4] | wb[5] << 8 | wb[6] << 16 | wb[7] << 24;
    if (nf < 1 || nf > MAXF || (nw - 8) % (8L * nf) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    long per = (nw - 8) / 8 / nf;      /* 2 + 2*C doubles per feature block */
    if (per < 4 || (per - 2) % 2 != 0) { fprintf(stderr, "bad weights size\n"); return 3; }
    int C = (int)((per - 2) / 2);
    if (C < 1 || C > 256 || nw != 8 + 8L * nf * (2 + 2L * C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 8), *sg = mu + nf;
    const double *W = sg + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[MAXD], z[MAXD], dv[MAXD], mag[MAXF], h1[MAXF], h2[MAXF], f[MAXF], sc[256];
    unsigned char out1[5] = {1, 0, 0, 0, 0};
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k < 2 || k > MAXD) { fprintf(stderr, "bad item %ld len %u\n", i, k); return 3; }
        int d = (int)k, h = d / 2;
        double m = 0, tot = 0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] / 255.0 * 8.0 - 4.0; m += v[j]; }
        m /= d; tot = m * d;
        double sd = 0;
        for (int j = 0; j < d; j++) { z[j] = v[j] - m; sd += z[j] * z[j]; }
        sd = sqrt(sd / d) + 1e-9;
        double rmax = 0, rmean = 0, zc = 0;
        for (int j = 0; j < d; j++) {
            double a = fabs(z[j]) / sd;
            if (a > rmax) rmax = a;
            rmean += a;
            if (a > 3.0) zc += 1.0;
        }
        rmean /= d; zc /= d;
        int nd = d - 1;
        double dmax = 0, dmean = 0, dvar = 0;
        for (int j = 0; j < nd; j++) { dv[j] = v[j + 1] - v[j]; double a = fabs(dv[j]); if (a > dmax) dmax = a; dmean += a; }
        dmean /= nd;
        for (int j = 0; j < nd; j++) { double t = dv[j] - dmean; dvar += t * t; }
        double dstd = sqrt(dvar / nd) + 1e-9;
        double split = 0, cs = 0;
        for (int s = 1; s < d; s++) {
            cs += v[s - 1];
            double sh = fabs(cs / s - (tot - cs) / (d - s));
            if (sh > split) split = sh;
        }
        int nk = nf - 10; if (nk > 8) nk = 8; if (nk < 1) nk = 1;
        double msum = 0;
        for (int kk = 1; kk <= nk; kk++) {
            double re = 0, im = 0;
            for (int j = 0; j < d; j++) {
                double a = -2.0 * M_PI * (double)kk * j / d;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            mag[kk] = sqrt(re * re + im * im) / (d / 2.0);
            msum += mag[kk] * mag[kk];
        }
        double ent = 0;
        for (int kk = 1; kk <= nk; kk++) {
            double p = mag[kk] * mag[kk] / (msum + 1e-300);
            ent -= p * log(p + 1e-12);
        }
        double s1 = 0, s2 = 0;
        for (int kk = 1; kk <= nk; kk++) {
            double re = 0, im = 0;
            for (int j = 0; j < h; j++) {
                double a = -2.0 * M_PI * (double)kk * j / h;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            h1[kk] = sqrt(re * re + im * im) / (h / 2.0); s1 += h1[kk];
            re = 0; im = 0;
            for (int j = h; j < d; j++) {
                double a = -2.0 * M_PI * (double)kk * (j - h) / h;
                re += v[j] * cos(a); im += v[j] * sin(a);
            }
            h2[kk] = sqrt(re * re + im * im) / (h / 2.0); s2 += h2[kk];
        }
        double half = 0;
        for (int kk = 1; kk <= nk; kk++)
            half += fabs(h1[kk] / (s1 + 1e-12) - h2[kk] / (s2 + 1e-12));
        half /= 2.0;
        int q = 0;
        f[q++] = m; f[q++] = sd; f[q++] = rmax; f[q++] = rmean;
        f[q++] = dmax; f[q++] = dstd; f[q++] = split; f[q++] = zc;
        for (int kk = 1; kk <= nk; kk++) f[q++] = mag[kk];
        f[q++] = ent; f[q++] = half;
        if (q != nf) { fprintf(stderr, "feature mismatch %d != %d\n", q, nf); return 3; }
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < nf; j++) s += (f[j] - mu[j]) / sg[j] * W[(long)j * C + c];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        out1[4] = best;
        fwrite(out1, 1, 5, stdout);
    }
    return 0;
}
```

(The train.py above is complete and unchanged; the pair above replaces the earlier infer.c draft — use this cleaned version.)