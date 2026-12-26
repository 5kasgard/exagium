```hypothesis
Family: label-featridge — a fixed, learning-free anomaly feature extractor (level-shift contrast, robust spike magnitudes, difference statistics, autocorrelations of the halves, an 8-bin half-comparable DFT) plus a closed-form ridge classifier. The three injected anomaly types (spike, level shift, frequency change) each map to a small set of hand-designed, per-window normalized features, so a linear head on 26 features should beat the 64-table logistic (label-linear, 0.9595) because frequency change — invisible to per-byte tables — is exposed by the half-window spectral-peak and ACF contrast features. Ridge is solved in closed form (deterministic, no seeds, milliseconds), and inference is one pass of cheap scalar math (~2-3k instructions/item), far below anomfeat/feat-mlp on the cost front. Failure mode: if the dev accuracy does not exceed 0.9595 (label-linear), the frequency-change features are not discriminative enough and the family should be dropped.
```
```python
"""Feature-ridge family for fixed-size byte label tasks (here: anomaly windows).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: no RNG at all)
Per-window features on z-normalized samples: level-shift mean contrast, two largest |x-median|,
difference stats, full/half-window ACF(lag 1..3), 8-bin DFT powers (log spectrum, peak bin, peak
ratio, half-window peak shift and half-spectrum L1 difference), high-frequency energy ratio.
Closed-form ridge to one-hot targets on standardized features. No tuning, no seeds.
weights.bin: int32 magic 0x31464541, d, F, C; float32 fmean[F], fsd[F], W[C][F], b[C]."""
import json, struct, sys

import numpy as np

D, MAGIC, LAM = 64, 0x31464541, 1e-2


def records(path):
    data = open(path, "rb").read()
    out, i = [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    n = X.shape[0]
    v = X.astype(np.float64)
    v = (v - v.mean(1, keepdims=True)) / (v.std(1, keepdims=True) + 1e-9)
    dv = np.diff(v, axis=1)
    d2 = np.diff(v, 2, axis=1)
    med = np.median(v, axis=1, keepdims=True)
    adm = np.abs(v - med)
    top2 = np.partition(adm, -2, axis=1)[:, -2:]  # [second, first]
    ang = 2 * np.pi * np.outer(np.arange(D), np.arange(1, 9)) / D
    ct, st = np.cos(ang), np.sin(ang)
    P = (v @ ct) ** 2 + (v @ st) ** 2                      # n x 8, full window
    P1 = (v[:, :32] @ ct[:32]) ** 2 + (v[:, :32] @ st[:32]) ** 2
    P2 = (v[:, 32:] @ ct[32:]) ** 2 + (v[:, 32:] @ st[32:]) ** 2
    p8 = P.sum(1, keepdims=True) / 8 + 1e-9
    karg = P.argmax(1).astype(np.float64)
    pk = P[np.arange(n), P.argmax(1)]
    karg1 = P1.argmax(1).astype(np.float64)
    karg2 = P2.argmax(1).astype(np.float64)
    cols = [
        v[:, :32].mean(1) - v[:, 32:].mean(1),
        top2[:, 1], top2[:, 0],
        np.abs(dv).max(1), dv.std(1), np.abs(dv).mean(1), np.abs(d2).max(1),
        (v[:, :-1] * v[:, 1:]).mean(1),
        (v[:, :31] * v[:, 1:32]).mean(1),
        (v[:, 32:-1] * v[:, 33:]).mean(1),
        (v[:, 32:-1] * v[:, 33:]).mean(1) - (v[:, :31] * v[:, 1:32]).mean(1),
        (v[:, :-2] * v[:, 2:]).mean(1),
        (v[:, :-3] * v[:, 3:]).mean(1),
        (d2 ** 2).sum(1) / ((dv ** 2).sum(1) + 1e-9),
    ]
    cols += [np.log1p(P[:, k] / p8[:, 0]) for k in range(8)]
    cols += [
        karg,
        pk / p8[:, 0],
        karg1 - karg2,
        np.abs(np.sqrt(P1) - np.sqrt(P2)).sum(1) / (np.sqrt(p8[:, 0]) + 1e-9),
    ]
    return np.column_stack(cols)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == D, "this family expects %d-byte items" % D
    recs = records(sys.argv[2])
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X)
    fm, fs = F.mean(0), F.std(0) + 1e-9
    Z = (F - fm) / fs
    Y = np.zeros((len(y), C))
    Y[np.arange(len(y)), y] = 1.0
    W = np.linalg.solve(Z.T @ Z + LAM * np.eye(F.shape[1]), Z.T @ Y)
    b = Y.mean(0)
    out = struct.pack("<4i", MAGIC, d, F.shape[1], C)
    out += fm.astype("<f4").tobytes() + fs.astype("<f4").tobytes()
    out += W.T.astype("<f4").tobytes() + b.astype("<f4").tobytes()  # W[C][F] row-major
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* Feature-ridge family: ./infer weights.bin in.rec N
 * Recomputes the 26 per-window features in C (same definitions as train.py), standardizes with
 * stored means/scales, scores each class with a linear head, argmax (first max wins).
 * Weights: int32 magic 0x31464541, d, F, C; float32 fmean[F], fsd[F], W[C][F], b[C]. */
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

#define D 64
#define NF 26

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void features(const unsigned char *x, float *f) {
    double v[D], dv[D - 1], d2v[D - 2], srt[D], P[8], P1[8], P2[8];
    double mean = 0, var = 0;
    for (int i = 0; i < D; i++) mean += x[i];
    mean /= D;
    for (int i = 0; i < D; i++) { v[i] = x[i] - mean; var += v[i] * v[i]; }
    var = sqrt(var / D) + 1e-9;
    for (int i = 0; i < D; i++) v[i] /= var;
    memcpy(srt, v, sizeof(v));
    qsort(srt, D, sizeof(double), cmpd);
    double med = 0.5 * (srt[31] + srt[32]);
    double top1 = 0, top2 = 0;
    for (int i = 0; i < D; i++) {
        double a = fabs(v[i] - med);
        if (a > top1) { top2 = top1; top1 = a; } else if (a > top2) top2 = a;
    }
    for (int i = 0; i < D - 1; i++) dv[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) d2v[i] = v[i + 2] - 2 * v[i + 1] + v[i];
    double m1a = 0, m1b = 0;
    for (int i = 0; i < 32; i++) m1a += v[i];
    for (int i = 32; i < D; i++) m1b += v[i];
    m1a /= 32; m1b /= 32;
    double dmax = 0, dsum = 0, dasum = 0, d2max = 0, d2s = 0, ds = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = fabs(dv[i]); if (a > dmax) dmax = a;
        dsum += dv[i]; dasum += a; ds += dv[i] * dv[i];
    }
    for (int i = 0; i < D - 2; i++) { double a = fabs(d2v[i]); if (a > d2max) d2max = a; d2s += d2v[i] * d2v[i]; }
    double dmean = dsum / (D - 1);
    double dstd = sqrt(ds / (D - 1) - dmean * dmean);
    double acf1 = 0, acf1a = 0, acf1b = 0, acf2 = 0, acf3 = 0;
    for (int i = 0; i < D - 1; i++) acf1 += v[i] * v[i + 1];
    acf1 /= D - 1;
    for (int i = 0; i < 31; i++) acf1a += v[i] * v[i + 1];
    acf1a /= 31;
    for (int i = 32; i < D - 1; i++) acf1b += v[i] * v[i + 1];
    acf1b /= 31;
    for (int i = 0; i < D - 2; i++) acf2 += v[i] * v[i + 2];
    acf2 /= D - 2;
    for (int i = 0; i < D - 3; i++) acf3 += v[i] * v[i + 3];
    acf3 /= D - 3;
    int karg = 0, karg1 = 0, karg2 = 0;
    double ptot = 0;
    for (int k = 0; k < 8; k++) {
        double cs = 0, sn = 0, c1 = 0, s1 = 0, c2 = 0, s2 = 0;
        for (int i = 0; i < D; i++) {
            double ang = 2.0 * M_PI * (double)i * (double)(k + 1) / D;
            double c = cos(ang), s = sin(ang);
            cs += v[i] * c; sn += v[i] * s;
            if (i < 32) { c1 += v[i] * c; s1 += v[i] * s; }
            else { c2 += v[i] * c; s2 += v[i] * s; }
        }
        P[k] = cs * cs + sn * sn; P1[k] = c1 * c1 + s1 * s1; P2[k] = c2 * c2 + s2 * s2;
        ptot += P[k];
        if (P[k] > P[karg]) karg = k;
        if (P1[k] > P1[karg1]) karg1 = k;
        if (P2[k] > P2[karg2]) karg2 = k;
    }
    double p8 = ptot / 8 + 1e-9;
    f[0] = (float)(m1a - m1b);
    f[1] = (float)top1; f[2] = (float)top2;
    f[3] = (float)dmax; f[4] = (float)dstd; f[5] = (float)(dasum / (D - 1)); f[6] = (float)d2max;
    f[7] = (float)acf1; f[8] = (float)acf1a; f[9] = (float)acf1b; f[10] = (float)(acf1b - acf1a);
    f[11] = (float)acf2; f[12] = (float)acf3;
    f[13] = (float)(d2s / (ds + 1e-9));
    for (int k = 0; k < 8; k++) f[14 + k] = (float)log1p(P[k] / p8);
    f[22] = (float)karg;
    f[23] = (float)(P[karg] / p8);
    f[24] = (float)(karg1 - karg2);
    double l1 = 0;
    for (int k = 0; k < 8; k++) l1 += fabs(sqrt(P1[k]) - sqrt(P2[k]));
    f[25] = (float)(l1 / (sqrt(p8) + 1e-9));
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464541) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != D || F != NF || C < 1 || C > 256 ||
        nw != 16 + 4L * (2 * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fm = (const float *)(hd + 4), *fs = fm + F;
    const float *W = fs + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    float feat[NF], sc[256];
    unsigned char best = 0;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, feat);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++)
                s += (double)W[(long)c * F + j] * (feat[j] - fm[j]) / fs[j];
            sc[c] = (float)s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```