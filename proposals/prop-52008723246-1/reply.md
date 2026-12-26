```hypothesis
Family: label-anolytic — analytic anomaly features plus a linear (logistic) head, exported as a single dot-product.
The three anomaly types in the card are each caught by one cheap deterministic feature: an 8sd spike is the max
deviation from the window median (MAD-scaled), a +6sd level shift is the |mean(first half) − mean(last half)|,
and a frequency change shows up as Goertzel magnitudes computed separately on the two 32-sample halves
(full-window and per-half magnitudes at k = 1..8 cycles). 29 features total, standardized on train, folded into
the weights so infer.c just computes features and one dot product: far cheaper than any learned-per-byte table,
and far more task-aligned than generic per-byte models, so it should beat label-linear's accuracy (its linear
head sees features a byte-table linear model cannot represent) at ~5k instructions/item. Failure signature: if
dev accuracy stays near the 0.895 majority floor or below ~0.96, the features miss the injected anomaly
statistics and this family does not work here.
```

```python
"""label-anolytic: analytic anomaly features + logistic head for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed-free full-batch Adam)
Features (double): MAD-scaled max |x - median| (spike), |mean h1 - mean h2|/scale (level shift), std,
max/mean |first difference|, Goertzel magnitudes at k=1..8 cycles over the full window and over each
32-sample half. Standardization is folded into the exported weights.
Weights: int32 magic 0x414E4631, int32 nf; float32 w[nf], float32 b. Predict class 1 iff b + w.f > 0."""
import json, struct, sys

import numpy as np

K = 8
EPOCHS, LR, L2 = 500, 0.05, 1e-3
MAGIC = 0x414E4631


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    x = Xb.astype(np.float64) / 255.0 * 8.0 - 4.0
    n, d = x.shape
    h = d // 2
    med = np.median(x, axis=1)
    mad = np.median(np.abs(x - med[:, None]), axis=1)
    scale = np.where(mad > 0, 1.4826 * mad, 1.0)
    spike = np.max(np.abs(x - med[:, None]), axis=1) / scale
    lvl = np.abs(x[:, :h].mean(1) - x[:, h:].mean(1)) / scale
    std = x.std(1)
    df = np.diff(x, axis=1)
    dmax = np.max(np.abs(df), axis=1)
    dmean = np.mean(np.abs(df), axis=1)
    tf = np.arange(d)
    th = np.arange(h)
    F = [spike, lvl, std, dmax, dmean]
    for k in range(1, K + 1):
        e = np.exp(-2j * np.pi * k * tf / d)
        F.append(np.abs(x @ e) / d)
    for k in range(1, K + 1):
        e = np.exp(-2j * np.pi * k * th / h)
        F.append(np.abs(x[:, :h] @ e) / h)
        F.append(np.abs(x[:, h:] @ e) / h)
    return np.stack(F, axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(Xb)
    nf = F.shape[1]
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    S = (F - mu) / sd
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    t = 0
    for _ in range(EPOCHS):
        p = 1.0 / (1.0 + np.exp(-(S @ w + b)))
        gw = S.T @ (p - y) / len(y) + L2 * w
        gb = np.mean(p - y)
        t += 1
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * gb
    # fold standardization into raw-feature weights
    w_raw = w / sd
    b_raw = b - np.sum(w * mu / sd)
    out = struct.pack("<2i", MAGIC, nf) + w_raw.astype("<f4").tobytes() + struct.pack("<f", b_raw)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anolytic inference: ./infer weights.bin in.rec N
 * Recomputes the analytic features (must match train.py order) and applies one linear score.
 * Weights: int32 magic 0x414E4631, int32 nf, float32 w[nf], float32 b. Output: one byte per record. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define K 8
#define NF (5 + 3 * K)
#define D 64
#define HALF 32
#define MAGIC 0x414E4631

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (fread(b, 1, *n, f) != (size_t)*n) { fprintf(stderr, "short read %s\n", p); exit(3); }
    fclose(f);
    return b;
}

static int cmpd(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return x < y ? -1 : (x > y ? 1 : 0);
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t nf = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (magic != MAGIC || nf < 1 || nf > 4096 || nw != 8 + 4L * (nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *W = (const float *)(wb + 8);
    float bf;
    memcpy(&bf, wb + 8 + 4L * nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4;
        pos += 4 + k;
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double v[D], srt[D], dev[D];
        for (int j = 0; j < D; j++) v[j] = (double)r[j] / 255.0 * 8.0 - 4.0;
        memcpy(srt, v, sizeof v);
        qsort(srt, D, sizeof(double), cmpd);
        double med = 0.5 * (srt[D / 2 - 1] + srt[D / 2]);
        for (int j = 0; j < D; j++) dev[j] = fabs(v[j] - med);
        memcpy(srt, dev, sizeof dev);
        qsort(srt, D, sizeof(double), cmpd);
        double mad = 0.5 * (srt[D / 2 - 1] + srt[D / 2]);
        double scale = 1.4826 * mad;
        if (scale <= 0.0) scale = 1.0;
        double spike = 0.0;
        for (int j = 0; j < D; j++) if (dev[j] > spike) spike = dev[j];
        spike /= scale;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < HALF; j++) { m1 += v[j]; m2 += v[HALF + j]; }
        double lvl = fabs(m1 - m2) / HALF / scale;
        double mean = (m1 + m2) / D, var = 0.0;
        for (int j = 0; j < D; j++) var += (v[j] - mean) * (v[j] - mean);
        double std = sqrt(var / D);
        double dmax = 0.0, dmean = 0.0;
        for (int j = 0; j + 1 < D; j++) {
            double a = fabs(v[j + 1] - v[j]);
            if (a > dmax) dmax = a;
            dmean += a;
        }
        dmean /= D - 1;
        double f[NF];
        int q = 0;
        f[q++] = spike; f[q++] = lvl; f[q++] = std; f[q++] = dmax; f[q++] = dmean;
        for (int kk = 1; kk <= K; kk++) {
            double th = -2.0 * M_PI * (double)kk / (double)D;
            double c = cos(th), s = sin(th), re = 0.0, im = 0.0;
            for (int j = 0; j < D; j++) {
                double re2 = re * c - im * s, im2 = re * s + im * c;
                re = re2 + v[j]; im = im2;
            }
            f[q++] = sqrt(re * re + im * im) / D;
        }
        for (int kk = 1; kk <= K; kk++) {
            double th = -2.0 * M_PI * (double)kk / (double)HALF;
            double c = cos(th), s = sin(th);
            double re1 = 0.0, im1 = 0.0, re2 = 0.0, im2 = 0.0;
            for (int j = 0; j < HALF; j++) {
                double a = re1 * c - im1 * s, b = re1 * s + im1 * c;
                re1 = a + v[j]; im1 = b;
                a = re2 * c - im2 * s; b = re2 * s + im2 * c;
                re2 = a + v[HALF + j]; im2 = b;
            }
            f[q++] = sqrt(re1 * re1 + im1 * im1) / HALF;
            f[q++] = sqrt(re2 * re2 + im2 * im2) / HALF;
        }
        double sc = (double)bf;
        for (int j = 0; j < nf; j++) sc += (double)W[j] * f[j];
        unsigned char out = sc > 0.0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fputc(out, stdout);
    }
    return 0;
}
```