```hypothesis
Family: label-wavefeat — deterministic sinusoid-aware feature extraction plus L2 logistic
regression (IRLS). The task card says windows are noisy sinusoids and anomalies are one of three
structured events: a one-sample spike (±8 sd), a level shift (+6 sd), or a frequency change.
Raw per-byte linear/MLP tables must rediscover temporal/spectral structure implicitly; this family
computes it directly in closed form: robust outlier magnitude, max/mean first and second
differences, best split-point mean shift (level shifts anywhere in the window), 64-point DFT
power concentration, dominant-frequency index, high-frequency energy fraction (spikes),
autocorrelation at lags 1 and 3 (frequency changes), and range/roughness statistics.
Standardized features + Newton IRLS are deterministic (no RNG), fast (seconds), and inference is
18 features + a dot product per item — cheaper than any learned-table family. If dev accuracy
fails to beat label-linear, it means the injected anomalies are not well separated by these
classical statistics (e.g. they are too subtle relative to noise), which the dev score will show.
```

```python
"""label-wavefeat: deterministic sinusoid-aware features + L2 logistic regression (IRLS).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seedless)
Features per 64-byte window (y = b*8/255 - 4): mean, std, max|y-median|, max|d1|, max|d2|,
std(d1), max split-mean shift (s=8..56 step 8), dominant DFT bin k=1..16, dominant-power
fraction, high-frequency (k=10..31) power fraction, count of bins > 15% of max, autocorr lag1,
lag3, max|d2|/std(d2), range, mean|d1|, std(d2), max|d2|-mean|d2|.
Weights: int32 magic 0x31564157, F; float32 mu[F], inv[F], w[F], b."""
import json, struct, sys

import numpy as np

F = 18
LAM, ITERS = 1.0, 30
MAGIC = 0x31564157


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    n = Y.shape[0]
    d1 = np.diff(Y, axis=1)
    d2 = np.diff(Y, axis=1, n=2)
    out = np.empty((n, F))
    out[:, 0] = Y.mean(1)
    out[:, 1] = Y.std(1)
    med = np.median(Y, axis=1)
    out[:, 2] = np.abs(Y - med[:, None]).max(1)
    out[:, 3] = np.abs(d1).max(1)
    out[:, 4] = np.abs(d2).max(1)
    out[:, 5] = d1.std(1)
    sp = [np.abs(Y[:, :s].mean(1) - Y[:, s:].mean(1)) for s in range(8, 57, 8)]
    out[:, 6] = np.max(sp, axis=0)
    j = np.arange(64)
    P16 = np.empty((n, 16))
    P31 = np.empty((n, 31))
    for k in range(1, 32):
        A = Y @ np.cos(2 * np.pi * k * j / 64.0)
        B = Y @ np.sin(2 * np.pi * k * j / 64.0)
        P = A * A + B * B
        if k <= 16:
            P16[:, k - 1] = P
        P31[:, k - 1] = P
    out[:, 7] = P16.argmax(1) + 1.0
    out[:, 8] = P16.max(1) / P16.sum(1)
    out[:, 9] = P31[:, 9:].sum(1) / P31.sum(1)
    out[:, 10] = (P16 > 0.15 * P16.max(1, keepdims=True)).sum(1).astype(np.float64)
    mu = Y.mean(1, keepdims=True)
    yc = Y - mu
    den = np.maximum((yc * yc).sum(1), 1e-12)
    for i, l in enumerate((1, 3)):
        out[:, 11 + i] = (yc[:, :-l] * yc[:, l:]).sum(1) / den
    out[:, 13] = out[:, 4] / (d2.std(1) + 1e-9)
    out[:, 14] = Y.max(1) - Y.min(1)
    out[:, 15] = np.abs(d1).mean(1)
    out[:, 16] = d2.std(1)
    out[:, 17] = out[:, 4] - np.abs(d2).mean(1)
    return out


def main():
    json.load(open(sys.argv[1]))
    d = 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    f = feats(Y)
    n = f.shape[0]
    mu = f.mean(0)
    sd = f.std(0)
    safe = sd > 1e-9
    inv = np.where(safe, 1.0 / np.where(safe, sd, 1.0), 0.0)
    Z = (f - mu) * inv
    A = np.hstack([Z, np.ones((n, 1))])
    w = np.zeros(F + 1)
    idx = np.arange(F + 1)
    for _ in range(ITERS):
        p = 1.0 / (1.0 + np.exp(-(A @ w)))
        Wv = np.clip(p * (1.0 - p), 1e-4, None)
        g = A.T @ (p - y)
        g[:-1] += LAM * w[:-1]
        Hm = (A * Wv[:, None]).T @ A
        Hm[idx, idx] += LAM
        Hm[F, F] -= LAM  # bias unregularized
        Hm += 1e-6 * np.eye(F + 1)
        w -= np.linalg.solve(Hm, g)
    out = (struct.pack("<2i", MAGIC, F)
           + mu.astype("<f4").tobytes() + inv.astype("<f4").tobytes()
           + w.astype("<f4").tobytes())
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-wavefeat: deterministic sinusoid features + logistic score.
 * ./infer weights.bin in.rec N ; weights: int32 magic 0x31564157, F; f32 mu[F], inv[F], w[F], b.
 * Output record per item: one byte, 1 if score > 0 (anomaly), else 0. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define F 18
#define D 64
#define MAGIC 0x31564157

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

static void features(const unsigned char *xi, double *f) {
    double y[D], d1[D - 1], d2[D - 2], srt[D];
    for (int j = 0; j < D; j++) y[j] = xi[j] * (8.0 / 255.0) - 4.0;
    double sum = 0.0;
    for (int j = 0; j < D; j++) sum += y[j];
    double mean = sum / D;
    double var = 0.0;
    for (int j = 0; j < D; j++) var += (y[j] - mean) * (y[j] - mean);
    double sd = sqrt(var / D);
    memcpy(srt, y, sizeof(y));
    qsort(srt, D, sizeof(double), cmpd);
    double med = 0.5 * (srt[D / 2 - 1] + srt[D / 2]);
    double maxres = 0.0, mn = y[0], mx = y[0];
    for (int j = 0; j < D; j++) {
        double a = fabs(y[j] - med);
        if (a > maxres) maxres = a;
        if (y[j] < mn) mn = y[j];
        if (y[j] > mx) mx = y[j];
    }
    for (int j = 0; j < D - 1; j++) d1[j] = y[j + 1] - y[j];
    for (int j = 0; j < D - 2; j++) d2[j] = d1[j + 1] - d1[j];
    double maxd1 = 0.0, s1 = 0.0, s1s = 0.0, meand1 = 0.0;
    for (int j = 0; j < D - 1; j++) {
        double a = fabs(d1[j]);
        if (a > maxd1) maxd1 = a;
        meand1 += a;
        s1 += d1[j]; s1s += d1[j] * d1[j];
    }
    double sd1 = sqrt(s1s / (D - 1) - (s1 / (D - 1)) * (s1 / (D - 1)));
    meand1 /= (D - 1);
    double maxd2 = 0.0, a2 = 0.0, s2 = 0.0, s2s = 0.0;
    for (int j = 0; j < D - 2; j++) {
        double a = fabs(d2[j]);
        if (a > maxd2) maxd2 = a;
        a2 += a;
        s2 += d2[j]; s2s += d2[j] * d2[j];
    }
    double sd2 = sqrt(s2s / (D - 2) - (s2 / (D - 2)) * (s2 / (D - 2)));
    a2 /= (D - 2);
    double splitmax = 0.0;
    for (int s = 8; s <= 56; s += 8) {
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < s; j++) m1 += y[j];
        for (int j = s; j < D; j++) m2 += y[j];
        double a = fabs(m1 / s - m2 / (D - s));
        if (a > splitmax) splitmax = a;
    }
    double P16[16], tot31 = 0.0, hi = 0.0;
    double maxP16 = 0.0, sumP16 = 0.0;
    int kbest = 1, nk = 0;
    for (int k = 1; k <= 31; k++) {
        double A = 0.0, B = 0.0;
        for (int j = 0; j < D; j++) {
            double th = 2.0 * M_PI * k * j / 64.0;
            A += y[j] * cos(th);
            B += y[j] * sin(th);
        }
        double P = A * A + B * B;
        tot31 += P;
        if (k >= 10) hi += P;
        if (k <= 16) {
            P16[k - 1] = P;
            sumP16 += P;
        }
    }
    maxP16 = P16[0];
    for (int k = 1; k < 16; k++) {
        if (P16[k] > maxP16) { maxP16 = P16[k]; kbest = k + 1; }
    }
    for (int k = 0; k < 16; k++) if (P16[k] > 0.15 * maxP16) nk++;
    double den = 0.0;
    for (int j = 0; j < D; j++) { double c = y[j] - mean; den += c * c; }
    if (den < 1e-12) den = 1e-12;
    double ac[2];
    int lags[2] = {1, 3};
    for (int i = 0; i < 2; i++) {
        int l = lags[i];
        double num = 0.0;
        for (int j = 0; j + l < D; j++) num += (y[j] - mean) * (y[j + l] - mean);
        ac[i] = num / den;
    }
    f[0] = mean; f[1] = sd; f[2] = maxres; f[3] = maxd1; f[4] = maxd2; f[5] = sd1;
    f[6] = splitmax; f[7] = (double)kbest; f[8] = maxP16 / sumP16; f[9] = hi / tot31;
    f[10] = (double)nk; f[11] = ac[0]; f[12] = ac[1];
    f[13] = maxd2 / (sd2 + 1e-9); f[14] = mx - mn; f[15] = meand1; f[16] = sd2;
    f[17] = maxd2 - a2;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    if (nw < 0) {}
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic = wb[0] | wb[1] << 8 | wb[2] << 16 | (int32_t)wb[3] << 24;
    int32_t ff = wb[4] | wb[5] << 8 | wb[6] << 16 | (int32_t)wb[7] << 24;
    if (magic != MAGIC || ff != F || nw != 8 + 12L * F + 4) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 8);
    const float *inv = mu + F;
    const float *w = inv + F;
    float bias = *(const float *)(inv + 2 * F);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        double s = bias;
        for (int j = 0; j < F; j++) s += w[j] * ((f[j] - mu[j]) * inv[j]);
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```