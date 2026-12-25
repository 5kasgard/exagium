```hypothesis
Family: label-resfeat — a hand-crafted temporal-residual + spectrum feature extractor feeding a logistic
classifier (no trees, no n-grams, no lookup tables: a new family).
Why: the anomalies are physically structured in time — an injected spike is a huge second difference relative
to the local smoothness, a level shift is a persistent offset between window halves, and a frequency change
moves the dominant DFT bin and reshapes the 64-point spectrum. A per-byte linear/table model (label-linear)
must learn these transformations implicitly from 64 quantized inputs; explicit residual, split-mean and
per-bin magnitude features expose them directly, so a small linear head on ~52 informative, z-scored
features should beat label-linear's raw-table accuracy on this 10%-positive task at similar or lower
inference cost (one 52-dot-product per item). Failure signature: if dev accuracy of resfeat is at or below
label-linear's (i.e. the majority floor + little gain), the crafted features are not capturing the injected
perturbations and the family should be dropped.
```

```python
"""label-resfeat: hand-crafted temporal/spectral features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (double, computed identically in infer.c): window stats, first/second differences, half/split
means, and 64-point DFT magnitudes (k=1..31) of the mean-removed signal. Features z-scored on train,
logistic regression trained full-batch with Adam, positive class weighted to balance.
weights.bin: int32 magic 0x52463131, F, C, 0; float32 mu[F], sd[F], W[C*F], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, STEPS = 1, 0.05, 1e-3, 4000


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n,64) uint8 -> (n,F) float64, matching infer.c exactly
    n, d = X.shape
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    d1 = v[:, 1:] - v[:, :-1]
    d2 = d1[:, 1:] - d1[:, :-1]
    ad2 = np.abs(d2)
    med_ad2 = np.median(ad2, axis=1)
    half = d // 2
    m1 = v[:, :half].mean(axis=1)
    m2 = v[:, half:].mean(axis=1)
    sd = v.std(axis=1)
    sd[sd == 0] = 1.0
    cols = [v.mean(axis=1), sd, np.abs(v - v.mean(axis=1, keepdims=True)).max(axis=1),
            np.abs(v - np.median(v, axis=1, keepdims=True)).max(axis=1),
            d1.max(axis=1), d1.min(axis=1), np.abs(d1).mean(axis=1),
            ad2.max(axis=1), med_ad2, ad2.max(axis=1) / (med_ad2 + 0.01),
            m2 - m1, (m2 - m1) / sd]
    for s in (16, 32, 48):
        cols.append(np.abs(v[:, s:].mean(axis=1) - v[:, :s].mean(axis=1)) / sd)
    # DFT magnitudes k=1..31 of mean-removed signal
    vm = v - v.mean(axis=1, keepdims=True)
    idx = np.arange(d)
    mags = np.empty((n, d // 2 - 1))
    for k in range(1, d // 2):
        ang = 2.0 * math.pi * k * idx / d
        re = vm @ np.cos(ang)
        im = vm @ np.sin(ang)
        mags[:, k - 1] = np.hypot(re, im)
    tot = mags.sum(axis=1)
    dom = mags.max(axis=1)
    domk = mags.argmax(axis=1).astype(np.float64) + 1.0
    ehi = mags[:, 16:].sum(axis=1)
    elo = mags[:, :8].sum(axis=1)
    cols += [tot, dom, domk, ehi / (tot + 1e-9), elo / (tot + 1e-9), dom / (tot + 1e-9)]
    cols += [mags[:, k] for k in range(mags.shape[1])]
    return np.stack(cols, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = feats(X[:1]).shape[1]
    Z = feats(X)
    mu = Z.mean(axis=0)
    sd = Z.std(axis=0)
    sd[sd == 0] = 1.0
    Zs = (Z - mu) / sd
    n = len(y)
    wpos = (n - y.sum()) / max(y.sum(), 1)
    sw = np.where(y == 1, wpos, 1.0)
    rng = np.random.default_rng(SEED)
    W = np.zeros((C, F))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(STEPS):
        s = Zs @ W.T + b
        s = s - s.max(axis=1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        gW = (P * sw[:, None]).T @ Zs / sw.sum() + L2 * W
        gb = (P * sw[:, None]).sum(axis=0) / sw.sum()
        t += 1
        for p, g, m, vv in ((W, gW, mW, vW), (b, gb, mb, vb)):
            m *= 0.9; m += 0.1 * g
            vv *= 0.999; vv += 0.001 * g * g
            p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x52463131, F, C, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N — computes the same temporal/spectral features as train.py
 * (in double), z-scores with stored mu/sd, argmax over the linear head. Output: one byte per record.
 * Format: int32 magic 0x52463131, F, C, 0; float32 mu[F], sd[F], W[C*F], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAXF 64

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

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

static double median(double *a, int n) { /* sorts a copy in place; a is scratch */
    qsort(a, n, sizeof(double), cmpd);
    return (n & 1) ? a[n / 2] : 0.5 * (a[n / 2 - 1] + a[n / 2]);
}

static double fabs1(double x) { return x < 0 ? -x : x; }

static void features(const unsigned char *xi, double *f) {
    double v[D], d1[D - 1], ad2[D - 2], scratch[D], mags[D / 2 - 1];
    for (int i = 0; i < D; i++) v[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double mean = 0; for (int i = 0; i < D; i++) mean += v[i]; mean /= D;
    for (int i = 0; i < D - 1; i++) d1[i] = v[i + 1] - v[i];
    for (int i = 0; i < D - 2; i++) { ad2[i] = fabs1(d1[i + 1] - d1[i]); scratch[i] = ad2[i]; }
    double med_ad2 = median(scratch, D - 2);
    double m1 = 0, m2 = 0;
    for (int i = 0; i < D / 2; i++) { m1 += v[i]; m2 += v[i + D / 2]; }
    m1 /= D / 2; m2 /= D / 2;
    double var = 0; for (int i = 0; i < D; i++) var += (v[i] - mean) * (v[i] - mean); var /= D;
    double sd = sqrt(var); if (sd == 0) sd = 1.0;
    double maxabsmean = 0, medv;
    for (int i = 0; i < D; i++) scratch[i] = v[i];
    medv = median(scratch, D);
    for (int i = 0; i < D; i++) { double a = fabs1(v[i] - mean); if (a > maxabsmean) maxabsmean = a; }
    double maxabsmed = 0;
    for (int i = 0; i < D; i++) { double a = fabs1(v[i] - medv); if (a > maxabsmed) maxabsmed = a; }
    double d1max = d1[0], d1min = d1[0], ad1m = 0, ad2max = 0;
    for (int i = 0; i < D - 1; i++) { if (d1[i] > d1max) d1max = d1[i]; if (d1[i] < d1min) d1min = d1[i]; ad1m += fabs1(d1[i]); }
    ad1m /= D - 1;
    for (int i = 0; i < D - 2; i++) if (ad2[i] > ad2max) ad2max = ad2[i];
    int o = 0;
    f[o++] = mean; f[o++] = sd; f[o++] = maxabsmean; f[o++] = maxabsmed;
    f[o++] = d1max; f[o++] = d1min; f[o++] = ad1m;
    f[o++] = ad2max; f[o++] = med_ad2; f[o++] = ad2max / (med_ad2 + 0.01);
    f[o++] = m2 - m1; f[o++] = (m2 - m1) / sd;
    int splits[3] = {16, 32, 48};
    for (int sI = 0; sI < 3; sI++) {
        int s = splits[sI], na = 0; double a1 = 0, a2 = 0;
        for (int i = 0; i < s; i++) { a1 += v[i]; na++; }
        for (int i = s; i < D; i++) a2 += v[i];
        a1 /= s; a2 /= D - s;
        f[o++] = fabs1(a2 - a1) / sd;
    }
    double vm[D];
    for (int i = 0; i < D; i++) vm[i] = v[i] - mean;
    double tot = 0;
    for (int k = 1; k < D / 2; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < D; i++) {
            double ang = 2.0 * M_PI * k * i / D;
            re += vm[i] * cos(ang); im += vm[i] * sin(ang);
        }
        mags[k - 1] = sqrt(re * re + im * im);
        tot += mags[k - 1];
    }
    int nk = D / 2 - 1;
    double dom = mags[0]; int domk = 0;
    double ehi = 0, elo = 0;
    for (int k = 0; k < nk; k++) {
        if (mags[k] > dom) { dom = mags[k]; domk = k; }
        if (k >= 16) ehi += mags[k];
        if (k < 8) elo += mags[k];
    }
    f[o++] = tot; f[o++] = dom; f[o++] = (double)domk + 1.0;
    f[o++] = ehi / (tot + 1e-9); f[o++] = elo / (tot + 1e-9); f[o++] = dom / (tot + 1e-9);
    for (int k = 0; k < nk; k++) f[o++] = mags[k];
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x52463131) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F < 1 || F > MAXF || C < 1 || C > 256 || nw != 16 + 4L * (2L * F + (long)C * F + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sg = mu + F;
    const float *W = sg + F, *b = W + (long)C * F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int j = 0; j < F; j++) s += ((f[j] - (double)mu[j]) / (double)sg[j]) * (double)W[(long)c * F + j];
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```