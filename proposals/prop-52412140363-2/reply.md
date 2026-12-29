```hypothesis
Family: label-featlog — handcrafted signal features (mean/std, spike score vs median, first/second
difference stats, linear-detrend residual stats, max split mean-shift, DFT power at k=1..6, top-power
ratio and high-frequency ratio) + multinomial logistic regression trained with balanced class weights.
The three anomaly types are exactly what these features separate: spikes dominate diff/median features,
level shifts dominate the split-mean feature, frequency changes flatten the top-power ratio and raise
the high-frequency ratio, while the base noisy sinusoid concentrates power at one low frequency.
A convex, zero-init logistic head is deterministic without seeds and cheap at inference (~18 features,
one 18x2 dot product per item), so it should beat label-linear's accuracy (which must learn the
detrending/spectral structure from raw tables) at comparable or lower per-item cost.
Failure signature: dev accuracy at or below the ~0.905 majority floor, or no gain over label-linear,
would show the chosen features do not capture the injected anomaly modes.
```

```python
"""Feature + logistic family for fixed-length ordinal signal windows (anomaly detection).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless: convex zero-init)
18 handcrafted features per window: mean, std, max|y-median|, max/mean/std of first diffs, max |second diff|,
linear-detrend residual std and max-abs, max split mean-shift, DFT power at k=1..6, top-power ratio,
high-frequency power ratio. Standardized, then softmax regression with balanced class weights (Adam).
Weights: int32 magic 0x46544C31, nf, C, d; float32 mu[nf], sd[nf], W[nf][C], b[C]."""
import json, struct, sys

import numpy as np

NF_EPOCHS, LR, L2 = 500, 0.05, 1e-3
MAGIC = 0x46544C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(y):
    L = len(y)
    t = np.arange(L, dtype=np.float64)
    mean = y.mean()
    std = y.std()
    spike = np.abs(y - np.median(y)).max()
    d1 = np.diff(y)
    d2 = np.diff(d1)
    st = t.sum(); s2 = (t * t).sum(); sy = y.sum(); sty = (t * y).sum()
    den = L * s2 - st * st
    slope = (L * sty - st * sy) / (den if abs(den) > 1e-12 else 1.0)
    icpt = (sy - slope * st) / L
    r = y - (icpt + slope * t)
    lo, hi = L // 8, L - L // 8
    cs = np.cumsum(y)
    split = 0.0
    for s in range(lo, hi + 1):
        d = abs((cs[s - 1] / s) - ((cs[-1] - cs[s - 1]) / (L - s)))
        if d > split:
            split = d
    c = y - mean
    pk = []
    for k in range(1, 7):
        ang = 2.0 * np.pi * k * t / L
        a = (c * np.cos(ang)).sum(); b = (c * np.sin(ang)).sum()
        pk.append((a * a + b * b) / (L * L))
    pk = np.array(pk)
    v = std * std + 1e-12
    top = pk.max() / v
    hir = pk[3:].sum() / v
    return [mean, std, spike, np.abs(d1).max(), np.abs(d1).mean(), d1.std(),
            np.abs(d2).max(), r.std(), np.abs(r).max(), split,
            pk[0], pk[1], pk[2], pk[3], pk[4], pk[5], top, hir]


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Y = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    F = np.array([feats(row) for row in Y])
    nf = F.shape[1]
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd < 1e-6, 1.0, sd)
    Z = (F - mu) / sd
    n = len(y)
    cw = n / (2.0 * np.maximum(np.bincount(y, minlength=C), 1))
    W = np.zeros((nf, C)); b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    ridx = np.arange(n)
    for t in range(1, NF_EPOCHS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S); P /= P.sum(1, keepdims=True)
        P[ridx, y] -= 1.0
        P *= cw[y][:, None]
        P /= n
        gW = Z.T @ P + L2 * W
        gb = P.sum(0)
        for p, g, m, v in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            v *= 0.999; v += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, nf, C, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Feature + logistic family: ./infer weights.bin in.rec N
 * Recomputes the same 18 features as train.py (double precision), standardizes with stored mu/sd,
 * applies stored softmax weights, writes the argmax class byte per record. Mirrors train.py exactly. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAGIC 0x46544C31
#define NFEAT 18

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : x > y ? 1 : 0;
}

static void feats(const unsigned char *xb, int L, double *f) {
    double *y = malloc(sizeof(double) * L);
    for (int i = 0; i < L; i++) y[i] = xb[i] / 255.0 * 8.0 - 4.0;
    double sum = 0.0;
    for (int i = 0; i < L; i++) sum += y[i];
    double mean = sum / L;
    double var = 0.0;
    for (int i = 0; i < L; i++) var += (y[i] - mean) * (y[i] - mean);
    var /= L;
    double std = sqrt(var);
    double *srt = malloc(sizeof(double) * L);
    memcpy(srt, y, sizeof(double) * L);
    qsort(srt, L, sizeof(double), cmpd);
    double med = (L % 2) ? srt[L / 2] : 0.5 * (srt[L / 2 - 1] + srt[L / 2]);
    double spike = 0.0;
    for (int i = 0; i < L; i++) { double a = fabs(y[i] - med); if (a > spike) spike = a; }
    int l1 = L - 1, l2 = L - 2;
    double md1 = 0.0, sd1 = 0.0, ad1 = 0.0, maxd2 = 0.0;
    double *d1 = malloc(sizeof(double) * (l1 > 0 ? l1 : 1));
    for (int i = 0; i < l1; i++) {
        d1[i] = y[i + 1] - y[i];
        double a = fabs(d1[i]); ad1 += a; if (a > md1) md1 = a;
        sd1 += d1[i] * d1[i];
    }
    ad1 /= l1; sd1 = sqrt(sd1 / l1 - ad1 * ad1);
    for (int i = 0; i < l2; i++) {
        double dd = d1[i + 1] - d1[i];
        if (fabs(dd) > maxd2) maxd2 = fabs(dd);
    }
    double st = 0.0, s2 = 0.0, sy = sum, sty = 0.0;
    for (int i = 0; i < L; i++) { double t = i; st += t; s2 += t * t; sty += t * y[i]; }
    double den = (double)L * s2 - st * st;
    if (fabs(den) < 1e-12) den = 1.0;
    double slope = ((double)L * sty - st * sy) / den;
    double icpt = (sy - slope * st) / L;
    double rs = 0.0, rmax = 0.0;
    for (int i = 0; i < L; i++) {
        double r = y[i] - (icpt + slope * i);
        rs += r * r; if (fabs(r) > rmax) rmax = fabs(r);
    }
    rs = sqrt(rs / L);
    int lo = L / 8, hi = L - L / 8;
    double *cs = malloc(sizeof(double) * L);
    double run = 0.0;
    for (int i = 0; i < L; i++) { run += y[i]; cs[i] = run; }
    double split = 0.0;
    for (int s = lo; s <= hi; s++) {
        double d = fabs(cs[s - 1] / s - (cs[L - 1] - cs[s - 1]) / (L - s));
        if (d > split) split = d;
    }
    double vv = var + 1e-12;
    double pk[6], top = 0.0, hisum = 0.0;
    for (int k = 1; k <= 6; k++) {
        double a = 0.0, b = 0.0;
        for (int i = 0; i < L; i++) {
            double ang = 2.0 * M_PI * k * i / L;
            double c = y[i] - mean;
            a += c * cos(ang); b += c * sin(ang);
        }
        pk[k - 1] = (a * a + b * b) / ((double)L * L);
    }
    for (int k = 0; k < 6; k++) if (pk[k] > top) top = pk[k];
    top /= vv;
    for (int k = 3; k < 6; k++) hisum += pk[k];
    f[0] = mean; f[1] = std; f[2] = spike; f[3] = md1; f[4] = ad1; f[5] = sd1;
    f[6] = maxd2; f[7] = rs; f[8] = rmax; f[9] = split;
    for (int k = 0; k < 6; k++) f[10 + k] = pk[k];
    f[16] = top; f[17] = hisum / vv;
    free(y); free(srt); free(d1); free(cs);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2], d = hd[3];
    if (nf != NFEAT || C < 1 || C > 256 || d < 8 ||
        nw != 16 + 4L * ((long)nf * 2 + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + nf;
    const float *W = sd + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * nf);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        feats(xi, d, f);
        for (int c = 0; c < C; c++) {
            double v = b[c];
            for (int j = 0; j < nf; j++) v += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W[(long)j * C + c];
            s[c] = v;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        fputc(best, stdout);
    }
    return 0;
}
```