```hypothesis
Family: label-anofeat — a hand-crafted time-series feature extractor (mean, std, slope, first/second-difference stats, kurtosis, half-window mean/std split, lag-1 autocorrelation, zero crossings, MAD from median, max deviation from median, and a log ratio of high-band to low-band DFT energy over k=1..8) z-scored on train, followed by a small ReLU MLP (16 hidden) trained with Adam.
Why: label-linear's per-byte lookup tables cannot express order-dependent, window-global structure, but all three injected anomalies are exactly such structure: spikes give huge |second differences|, kurtosis and max-deviation-from-median; level shifts show up in the split-half mean/std comparison; frequency changes raise high-frequency DFT energy and zero crossings and lower lag-1 autocorrelation. 21 cheap features computed identically in Python (double) and C should separate classes almost linearly, so a tiny MLP on top should beat label-linear on dev accuracy at lower inference cost (21 features + 16 hidden units vs 64x256 table lookups).
Falsification: if dev accuracy of the exported model does not exceed the label-linear baseline (and majority 0.895), or the two training runs are not byte-identical / the checker rejects the feature mismatch between train and infer, the family fails and should be dropped.
```

```python
"""label-anofeat: hand-crafted time-series features + small ReLU MLP for anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Features (computed in float64, identical formulas in infer.c):
 mean, std, min, max, linear slope, mean/std/maxabs of first diff, mean/maxabs of second diff,
 kurtosis, mean/std of each half, lag-1 autocorr, zero crossings of (x-mean) and of first diff,
 MAD from median, max deviation from median, log((DFT k=5..8 energy+eps)/(k=1..4 energy+eps)).
Format: int32 magic 0x414E4F31, d, F, H, C; float32 mu[F], sd[F];
 if H: float32 W1[F][H], b1[H], W2[H][C], b2[C]; else W1[F][C], b1[C]."""
import json, math, struct, sys

import numpy as np

H = 16
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    m = x.mean(1)
    sd = x.std(1)
    d1 = np.diff(x, axis=1)
    d2 = x[:, 2:] - 2.0 * x[:, 1:-1] + x[:, :-2]
    xm = x - m[:, None]
    t = np.arange(64, dtype=np.float64) - 31.5
    slope = (xm * t).sum(1) / (t * t).sum()
    m1, m2 = x[:, :32].mean(1), x[:, 32:].mean(1)
    s1, s2 = x[:, :32].std(1), x[:, 32:].std(1)
    ac1 = (xm[:, :-1] * xm[:, 1:]).sum(1) / np.maximum((xm * xm).sum(1), 1e-12)
    zc = (xm[:, :-1] * xm[:, 1:] < 0).sum(1).astype(np.float64)
    zcd = (d1[:, :-1] * d1[:, 1:] < 0).sum(1).astype(np.float64)
    kurt = (xm ** 4).mean(1) / np.maximum(sd ** 4, 1e-12)
    xs = np.sort(x, axis=1)
    med = (xs[:, 31] + xs[:, 32]) / 2.0
    ad = np.abs(x - med[:, None])
    mad = (np.sort(ad, axis=1)[:, 31] + np.sort(ad, axis=1)[:, 32]) / 2.0
    maxdev = ad.max(1)
    idx = np.arange(64, dtype=np.float64)
    lo = np.zeros(n)
    hi = np.zeros(n)
    for k in range(1, 9):
        ang = 2.0 * math.pi * k * idx / 64.0
        re = (x * np.cos(ang)).sum(1)
        im = -(x * np.sin(ang)).sum(1)
        e = re * re + im * im
        if k <= 4:
            lo += e
        else:
            hi += e
    ratio = np.log((hi + 1e-12) / (lo + 1e-12))
    return np.stack([m, sd, x.min(1), x.max(1), slope,
                     d1.mean(1), d1.std(1), np.abs(d1).max(1),
                     np.abs(d2).mean(1), np.abs(d2).max(1), kurt,
                     m1, m2, s1, s2, ac1, zc, zcd, mad, maxdev, ratio], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd == 0] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True)
                P = np.exp(S)
                P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1
            h = np.maximum(a, 0)
            g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                mm, vv = state[i]
                mm *= 0.9; mm += 0.1 * gr
                vv *= 0.999; vv += 0.001 * gr * gr
                p -= LR * (mm / (1 - 0.9 ** t)) / (np.sqrt(vv / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<5i", 0x414E4F31, 64, k, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: hand-crafted features + small ReLU MLP. ./infer weights.bin in.rec N
 * Input records are 64 bytes; output records are 1 byte (class index).
 * Format: int32 magic 0x414E4F31, d, F, H, C; float32 mu[F], sd[F],
 * if H: float32 W1[F][H], b1[H], W2[H][C], b2[C]; else W1[F][C], b1[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 21

static int cmp_dbl(const void *a, const void *b) {
    double x = *(const double *)a, y = *(const double *)b;
    return (x > y) - (x < y);
}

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

static void features(const unsigned char *b, double *f) {
    double x[D], d1[D - 1], d2[D - 2], xm[D], t[D], ad[D], srt[D];
    for (int i = 0; i < D; i++) x[i] = (double)b[i] * (8.0 / 255.0) - 4.0;
    double m = 0; for (int i = 0; i < D; i++) m += x[i]; m /= D;
    double v = 0; for (int i = 0; i < D; i++) { xm[i] = x[i] - m; v += xm[i] * xm[i]; } v /= D;
    double sd = sqrt(v);
    for (int i = 0; i < D - 1; i++) d1[i] = x[i + 1] - x[i];
    for (int i = 0; i < D - 2; i++) d2[i] = x[i + 2] - 2.0 * x[i + 1] + x[i];
    double tsq = 0, cov = 0;
    for (int i = 0; i < D; i++) { t[i] = (double)i - 31.5; tsq += t[i] * t[i]; cov += xm[i] * t[i]; }
    double slope = cov / tsq;
    double m1 = 0, m2 = 0, v1 = 0, v2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[i + 32]; }
    m1 /= 32.0; m2 /= 32.0;
    for (int i = 0; i < 32; i++) { v1 += (x[i] - m1) * (x[i] - m1); v2 += (x[i + 32] - m2) * (x[i + 32] - m2); }
    v1 /= 32.0; v2 /= 32.0;
    double s1 = sqrt(v1), s2 = sqrt(v2);
    double num = 0, den = 0;
    for (int i = 0; i < D - 1; i++) { num += xm[i] * xm[i + 1]; den += xm[i] * xm[i]; }
    double ac1 = num / (den > 1e-12 ? den : 1e-12);
    double zc = 0, zcd = 0, k4 = 0, sq4 = 0;
    for (int i = 0; i < D - 1; i++) if (xm[i] * xm[i + 1] < 0) zc += 1.0;
    for (int i = 0; i < D - 2; i++) if (d1[i] * d1[i + 1] < 0) zcd += 1.0;
    for (int i = 0; i < D; i++) { double u = xm[i] * xm[i] * xm[i] * xm[i]; k4 += u; sq4 += xm[i] * xm[i]; }
    k4 /= D; sq4 /= D;
    double kurt = k4 / (sq4 * sq4 > 1e-24 ? sq4 * sq4 : 1e-24);
    memcpy(srt, x, sizeof(x)); qsort(srt, D, sizeof(double), cmp_dbl);
    double med = (srt[31] + srt[32]) / 2.0;
    for (int i = 0; i < D; i++) ad[i] = fabs(x[i] - med);
    memcpy(srt, ad, sizeof(ad)); qsort(srt, D, sizeof(double), cmp_dbl);
    double mad = (srt[31] + srt[32]) / 2.0;
    double maxdev = ad[0];
    for (int i = 1; i < D; i++) if (ad[i] > maxdev) maxdev = ad[i];
    double lo = 0, hi = 0;
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < D; i++) {
            double ang = 2.0 * M_PI * (double)k * (double)i / 64.0;
            re += x[i] * cos(ang);
            im -= x[i] * sin(ang);
        }
        double e = re * re + im * im;
        if (k <= 4) lo += e; else hi += e;
    }
    double ratio = log((hi + 1e-12) / (lo + 1e-12));
    double mn = x[0], mx = x[0];
    for (int i = 1; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double d1m = 0, d1v = 0, d1mx = fabs(d1[0]), d2m = 0, d2mx = fabs(d2[0]);
    for (int i = 0; i < D - 1; i++) d1m += d1[i]; d1m /= (D - 1);
    for (int i = 0; i < D - 1; i++) { double u = d1[i] - d1m; d1v += u * u; if (fabs(d1[i]) > d1mx) d1mx = fabs(d1[i]); }
    d1v /= (D - 1);
    for (int i = 0; i < D - 2; i++) { d2m += fabs(d2[i]); if (fabs(d2[i]) > d2mx) d2mx = fabs(d2[i]); }
    d2m /= (D - 2);
    f[0] = m; f[1] = sd; f[2] = mn; f[3] = mx; f[4] = slope;
    f[5] = d1m; f[6] = sqrt(d1v); f[7] = d1mx; f[8] = d2m; f[9] = d2mx; f[10] = kurt;
    f[11] = m1; f[12] = m2; f[13] = s1; f[14] = s2; f[15] = ac1;
    f[16] = zc; f[17] = zcd; f[18] = mad; f[19] = maxdev; f[20] = ratio;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 20 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], H = hd[3], C = hd[4];
    if (d != D || F != NF || H < 0 || H > 4096 || C < 1 || C > 256) { fprintf(stderr, "bad weights header\n"); return 3; }
    long body = 2L * F + (H ? (long)F * H + H + (long)H * C + C : (long)F * C + C);
    if (nw != 20 + 4L * body) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(hd + 5), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * (H ? H : C);
    const float *W2 = b1 + (H ? H : C), *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *fv = malloc(sizeof(double) * F);
    float *h = malloc(sizeof(float) * (H ? H : 1)), *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, fv);
        if (H) {
            for (int u = 0; u < H; u++) {
                double a = b1[u];
                for (int j = 0; j < F; j++) a += ((double)fv[j] - (double)mu[j]) / (double)sd[j] * (double)W1[(long)j * H + u];
                h[u] = a > 0.0 ? (float)a : 0.0f;
            }
            for (int c = 0; c < C; c++) {
                double a = b2[c];
                for (int u = 0; u < H; u++) a += (double)h[u] * (double)W2[(long)u * C + c];
                s[c] = (float)a;
            }
        } else {
            for (int c = 0; c < C; c++) {
                double a = b1[c];
                for (int j = 0; j < F; j++) a += ((double)fv[j] - (double)mu[j]) / (double)sd[j] * (double)W1[(long)j * C + c];
                s[c] = (float)a;
            }
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```