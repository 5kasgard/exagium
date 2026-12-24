```hypothesis
Family: label-anomalyfeat — a physical/signal feature extractor + L2 logistic regression tuned for the
three injected anomaly types (spike, level shift, frequency change). Instead of asking a linear model
over 256-way byte tables to discover time structure, we compute 13 deterministic features per 64-sample
window: mean, std, max|y|, max/mean |first difference|, mean |second difference|, first-half vs
second-half mean gap (level shift), residual statistics (std/max/mean-abs) after removing the DC term
plus the best single DFT harmonic over k=2..9 (frequency change and spike outliers), zero-crossing rate,
range, and a >3-sigma sample count (spike). A linear model on these should beat label-linear, whose
per-byte tables are shift/phase blind and must learn sinusoid shapes from raw byte indices; each anomaly
type here maps to an almost linearly separable feature direction. Fail signal: if dev accuracy of the
fitted logistic is not above label-linear's (and cost per item is far lower: 13 features vs 64 table
lookups and dot products), the family is not earning its features and should be dropped.
```

```python
"""label-anomalyfeat: signal features + L2 logistic regression for 64-sample byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG)
Features (double): mean, std, max|y|, max|d1|, mean|d1|, mean|d2|, |mean(h1)-mean(h2)|,
min-over-k residual std / max-abs / mean-abs after removing DC + k-th DFT harmonic (k=2..9),
zero-crossing rate of (y-mean), range, count(|y-mean| > 3*std).  NF=13.
Weights file: char magic[4]="ANF1", int32 NF, int32 C=2, float64 w[NF] (folded standardization),
float64 bias.  Size = 16 + 8*(NF+1)."""
import json, math, struct, sys

import numpy as np

NF = 13
KS = (2, 3, 4, 5, 6, 7, 8, 9)
STEPS, LR, L2 = 4000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    Y = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0          # (n, 64) decoded samples
    n, L = Y.shape
    F = np.empty((n, NF), dtype=np.float64)
    mean = Y.sum(1) / L
    F[:, 0] = mean
    yc = Y - mean[:, None]
    F[:, 1] = np.sqrt(np.maximum(0.0, (yc * yc).sum(1) / L))  # std (population)
    F[:, 2] = np.abs(Y).max(1)
    d1 = Y[:, 1:] - Y[:, :-1]
    F[:, 3] = np.abs(d1).max(1)
    F[:, 4] = np.abs(d1).sum(1) / (L - 1)
    d2 = Y[:, 2:] - 2.0 * Y[:, 1:-1] + Y[:, :-2]
    F[:, 5] = np.abs(d2).sum(1) / (L - 2)
    F[:, 6] = np.abs(Y[:, :L // 2].sum(1) - Y[:, L // 2:].sum(1)) / (L // 2)
    rstd = np.full(n, np.inf)
    rmax = np.zeros(n)
    rabs = np.zeros(n)
    idx = np.arange(L)
    for k in KS:
        th = 2.0 * math.pi * k * idx / L
        s, c = np.sin(th), np.cos(th)
        a = 2.0 / L * (Y * s).sum(1)
        b = 2.0 / L * (Y * c).sum(1)
        res = Y - (mean[:, None] + a[:, None] * s + b[:, None] * c)
        v = np.sqrt((res * res).sum(1) / L)
        better = v < rstd
        rstd = np.where(better, v, rstd)
        rmax = np.where(better, np.abs(res).max(1), rmax)
        rabs = np.where(better, np.abs(res).sum(1) / L, rabs)
    F[:, 7], F[:, 8], F[:, 9] = rstd, rmax, rabs
    F[:, 10] = (yc[:, :-1] * yc[:, 1:] < 0).sum(1) / (L - 1.0)
    F[:, 11] = Y.max(1) - Y.min(1)
    F[:, 12] = (np.abs(yc) > 3.0 * F[:, 1][:, None] + 1e-12).sum(1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n = len(y)
    F = features(X)
    mu, sd = F.mean(0), F.std(0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    w = np.zeros(NF)
    b = 0.0
    m = np.zeros(NF); v = np.zeros(NF); mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        s = Z @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) / n
        gw = Z.T @ g + L2 * w
        gb = g.sum()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    wf = w / sd                                   # fold standardization into the weights
    bf = b - float((w * mu / sd).sum())
    out = struct.pack("<4sii", b"ANF1", NF, 2) + wf.astype("<f8").tobytes() + struct.pack("<d", bf)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anomalyfeat: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes, computes the same 13 double features as train.py,
 * scores with folded logistic weights, writes one class byte (0/1) per record.
 * Weights: magic "ANF1", int32 NF, int32 C=2, double w[NF], double bias. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 13
static const int KS[8] = {2, 3, 4, 5, 6, 7, 8, 9};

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

static void features(const unsigned char *xb, double *F) {
    double y[64], sum = 0.0, sumsq = 0.0, maxabs = 0.0, md1 = 0.0, sd1 = 0.0, sd2 = 0.0;
    for (int i = 0; i < 64; i++) {
        y[i] = xb[i] * 8.0 / 255.0 - 4.0;
        sum += y[i]; sumsq += y[i] * y[i];
        if (fabs(y[i]) > maxabs) maxabs = fabs(y[i]);
    }
    double mean = sum / 64.0;
    double var = sumsq / 64.0 - mean * mean;
    double std = var > 0.0 ? sqrt(var) : 0.0;
    for (int i = 0; i < 63; i++) {
        double d = y[i + 1] - y[i];
        if (fabs(d) > md1) md1 = fabs(d);
        sd1 += fabs(d);
    }
    for (int i = 0; i < 62; i++) {
        double d = y[i + 2] - 2.0 * y[i + 1] + y[i];
        sd2 += fabs(d);
    }
    double s1 = 0.0, s2 = 0.0, mn = y[0], mx = y[0], zc = 0, cnt3 = 0;
    for (int i = 0; i < 32; i++) s1 += y[i];
    for (int i = 32; i < 64; i++) s2 += y[i];
    double rstd = INFINITY, rmax = 0.0, rabs = 0.0;
    for (int kk = 0; kk < 8; kk++) {
        int k = KS[kk];
        double a = 0.0, b = 0.0;
        for (int i = 0; i < 64; i++) {
            double th = 2.0 * M_PI * k * i / 64.0;
            a += y[i] * sin(th);
            b += y[i] * cos(th);
        }
        a *= 2.0 / 64.0; b *= 2.0 / 64.0;
        double v = 0.0, ma = 0.0, sa = 0.0;
        for (int i = 0; i < 64; i++) {
            double th = 2.0 * M_PI * k * i / 64.0;
            double r = y[i] - (mean + a * sin(th) + b * cos(th));
            v += r * r; sa += fabs(r);
            if (fabs(r) > ma) ma = fabs(r);
        }
        v = sqrt(v / 64.0); sa /= 64.0;
        if (v < rstd) { rstd = v; rmax = ma; rabs = sa; }
    }
    double prev = y[0] - mean;
    for (int i = 0; i < 64; i++) {
        if (y[i] < mn) mn = y[i];
        if (y[i] > mx) mx = y[i];
        if (fabs(y[i] - mean) > 3.0 * std + 1e-12) cnt3 += 1.0;
        if (i > 0) {
            double c = y[i] - mean;
            if (prev * c < 0.0) zc += 1.0;
            prev = c;
        }
    }
    F[0] = mean;                     F[1] = std;                 F[2] = maxabs;
    F[3] = md1;                      F[4] = sd1 / 63.0;          F[5] = sd2 / 62.0;
    F[6] = fabs(s1 - s2) / 32.0;     F[7] = rstd;                F[8] = rmax;
    F[9] = rabs;                     F[10] = zc / 63.0;          F[11] = mx - mn;
    F[12] = cnt3;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw != 16 + 8L * (NF + 1) || memcmp(wb, "ANF1", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t nf, nc;
    memcpy(&nf, wb + 4, 4); memcpy(&nc, wb + 8, 4);
    if (nf != NF || nc != 2) { fprintf(stderr, "bad weights header\n"); return 3; }
    const double *w = (const double *)(wb + 16);
    double bias;
    memcpy(&bias, wb + 16 + 8L * NF, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    unsigned char cls[1];
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(x + pos + 4, F);
        pos += 4 + k;
        double s = bias;
        for (int j = 0; j < NF; j++) s += w[j] * F[j];
        cls[0] = s > 0.0 ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```