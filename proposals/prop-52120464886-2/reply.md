```hypothesis
Family "anofeat-mlp": a ~38-dimensional deterministic per-window feature extractor (mean, std, range, skew, kurtosis,
max deviation from a rolling-7 median and from the global median, first/second difference stats, slope and residual
stats after linear detrend, and normalized DFT amplitudes plus energy ratios e_k/e_1 for k=2..8) feeding a small
ReLU MLP (H=12) trained with Adam. The three injected anomaly types map directly onto these features: spikes blow up
median-rolling deviation and max |d2|, level shifts show in the first8/last8 mean gap and detrended residuals, and
frequency changes move DFT energy from k=1 to higher k. Features are computed in double in infer.c, so per-item cost
is ~2k instructions (64-sample FFT-free DFT at 8 frequencies + tiny net), far below label-linear's table dot products
should be comparable or cheaper, while discriminating physics the byte-table linear model must learn sample-by-sample.
It fails to help if dev accuracy stays at or below label-linear's ~0.96, meaning the DFT/ratio features are not
separating frequency-change cases from the noisy sinusoid background.
```

```python
"""anofeat-mlp: deterministic anomaly features + small ReLU MLP for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features (float64 in train, double in infer.c, identical formulas): mean, std, max|x-med7|, max|x-med|,
mean|dx|, max|d2|, mean|d2|, dx range, value range, mean(first8)-mean(last8), LSQ slope, residual std after
mean+slope removal, max |residual|, skew, excess kurtosis, DFT a_k,b_k for k=1..8 (x mean-removed, /64),
and energy ratios e_k/e_1 for k=2..8. Standardized with train mu/sd stored in the weights file.
weights.bin: int32 magic 0x414E4631, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

H = 12
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
NFFT = 8


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xu):
    x = Xu.astype(np.float64) * 8.0 / 255.0 - 4.0          # (n, 64)
    n, d = x.shape
    i = np.arange(d, dtype=np.float64)
    mean = x.mean(axis=1)
    xc = x - mean[:, None]
    sd = x.std(axis=1)
    sdg = np.where(sd > 0, sd, 1.0)
    xp = np.pad(x, ((0, 0), (3, 3)), mode="edge")
    w = np.lib.stride_tricks.sliding_window_view(xp, 7, axis=1)          # (n, 64, 7)
    med7 = np.median(w, axis=2)
    med = np.median(x, axis=1)
    dx = np.diff(x, axis=1)
    d2 = np.diff(dx, axis=1)
    imi = i.mean()
    denom = ((i - imi) ** 2).sum()
    slope = (xc * (i - imi)).sum(axis=1) / denom
    resid = xc - slope[:, None] * (i - imi)
    z3 = ((x - mean[:, None]) ** 3).mean(axis=1) / sdg ** 3
    z4 = ((x - mean[:, None]) ** 4).mean(axis=1) / sdg ** 4 - 3.0
    ang = 2.0 * math.pi * np.arange(1, NFFT + 1)[None, :, None] * i[None, None, :] / d
    cosb = np.cos(ang); sinb = np.sin(ang)                                # (8, 64)
    a = (xc[:, None, :] * cosb[None]).sum(axis=2) / d                     # (n, 8)
    b = (xc[:, None, :] * sinb[None]).sum(axis=2) / d
    e1 = a[:, 0] ** 2 + b[:, 0] ** 2 + 1e-12
    F = np.concatenate([
        mean[:, None], sd[:, None],
        np.abs(x - med7[:, None]).max(axis=1)[:, None],
        np.abs(x - med[:, None]).max(axis=1)[:, None],
        np.abs(dx).mean(axis=1)[:, None],
        np.abs(d2).max(axis=1)[:, None],
        np.abs(d2).mean(axis=1)[:, None],
        (dx.max(axis=1) - dx.min(axis=1))[:, None],
        (x.max(axis=1) - x.min(axis=1))[:, None],
        (x[:, :8].mean(axis=1) - x[:, -8:].mean(axis=1))[:, None],
        slope[:, None],
        resid.std(axis=1)[:, None],
        np.abs(resid).max(axis=1)[:, None],
        z3[:, None], z4[:, None],
        a, b,
        (a[:, 1:] ** 2 + b[:, 1:] ** 2) / e1[:, None],
    ], axis=1)
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    rng = np.random.default_rng(SEED)
    Fraw = features(X)
    F = Fraw.shape[1]
    mu = Fraw.mean(axis=0)
    s = Fraw.std(axis=0); s = np.where(s > 0, s, 1.0)
    Z = ((Fraw - mu) / s).astype(np.float32)
    n, k = Z.shape
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32); b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32); b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]

            def sg(S):
                S = S - S.max(axis=1, keepdims=True); P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
                P[np.arange(len(yy)), yy] -= 1.0
                return (P / len(yy)).astype(np.float32)

            a = z @ W1 + b1; h = np.maximum(a, 0); g = sg(h @ W2 + b2)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), h.T @ g + L2 * W2, g.sum(0)]
            t += 1
            for j, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[j]
                m *= 0.9; m += 0.1 * gr; v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x414E4631, F, H, C)
    out += mu.astype("<f4").tobytes() + s.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-mlp: ./infer weights.bin in.rec N
 * Features recomputed per record in double (same formulas as train.py), standardized, then a small ReLU MLP.
 * weights.bin: int32 magic 0x414E4631, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NFFT 8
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
    return x < y ? -1 : x > y ? 1 : 0;
}

static double median7(double *v) {
    qsort(v, 7, sizeof(double), cmpd);
    return v[3];
}

/* F = 15 + 2*NFFT + (NFFT-1) = 38 */
static void features(const unsigned char *bu, double *f) {
    double x[64], xc[64], dx[63], d2[62], w[7], resid[64];
    double xp[70];
    for (int i = 0; i < 64; i++) x[i] = (double)bu[i] * 8.0 / 255.0 - 4.0;
    double mean = 0; for (int i = 0; i < 64; i++) mean += x[i]; mean /= 64.0;
    double var = 0; for (int i = 0; i < 64; i++) { xc[i] = x[i] - mean; var += xc[i] * xc[i]; }
    double sd = sqrt(var / 64.0); if (sd <= 0) sd = 1.0;
    for (int i = 0; i < 70; i++) xp[i] = x[i < 3 ? 0 : (i > 66 ? 63 : i - 3)];
    double maxmed7 = 0, medv[64], sum3 = 0, sum4 = 0;
    for (int i = 0; i < 64; i++) {
        for (int j = 0; j < 7; j++) w[j] = xp[i + j];
        medv[i] = median7(w);
        double e = fabs(x[i] - medv[i]); if (e > maxmed7) maxmed7 = e;
        double t = x[i] - mean; sum3 += t * t * t; sum4 += t * t * t * t;
    }
    /* global median (copy of sorted x) */
    double xs[64]; memcpy(xs, x, sizeof(xs)); qsort(xs, 64, sizeof(double), cmpd);
    double med = 0.5 * (xs[31] + xs[32]);
    double maxmed = 0;
    for (int i = 0; i < 64; i++) { double e = fabs(x[i] - med); if (e > maxmed) maxmed = e; }
    for (int i = 0; i < 63; i++) dx[i] = x[i + 1] - x[i];
    for (int i = 0; i < 62; i++) d2[i] = dx[i + 1] - dx[i];
    double adx = 0, ad2 = 0, mxd2 = 0, mndx = dx[0], mxdx = dx[0], mn = x[0], mx = x[0];
    for (int i = 0; i < 63; i++) { adx += fabs(dx[i]); if (dx[i] < mndx) mndx = dx[i]; if (dx[i] > mxdx) mxdx = dx[i]; }
    for (int i = 0; i < 62; i++) { ad2 += fabs(d2[i]); if (fabs(d2[i]) > mxd2) mxd2 = fabs(d2[i]); }
    for (int i = 0; i < 64; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    double m8 = 0, l8 = 0;
    for (int i = 0; i < 8; i++) { m8 += x[i]; l8 += x[63 - i]; }
    m8 /= 8.0; l8 /= 8.0;
    double imi = 31.5, denom = 0, sl = 0, rvar = 0, rmax = 0;
    for (int i = 0; i < 64; i++) { double t = i - imi; denom += t * t; sl += xc[i] * t; }
    sl /= denom;
    for (int i = 0; i < 64; i++) {
        resid[i] = xc[i] - sl * (i - imi);
        rvar += resid[i] * resid[i];
        if (fabs(resid[i]) > rmax) rmax = fabs(resid[i]);
    }
    rvar = sqrt(rvar / 64.0);
    double a[NFFT], b[NFFT], e1;
    for (int kk = 1; kk <= NFFT; kk++) {
        double c = 0, s = 0;
        for (int i = 0; i < 64; i++) {
            double ang = 2.0 * M_PI * (double)kk * (double)i / 64.0;
            c += xc[i] * cos(ang); s += xc[i] * sin(ang);
        }
        a[kk - 1] = c / 64.0; b[kk - 1] = s / 64.0;
    }
    e1 = a[0] * a[0] + b[0] * b[0] + 1e-12;
    int o = 0;
    f[o++] = mean; f[o++] = sqrt(var / 64.0); f[o++] = maxmed7; f[o++] = maxmed;
    f[o++] = adx / 63.0; f[o++] = mxd2; f[o++] = ad2 / 62.0;
    f[o++] = mxdx - mndx; f[o++] = mx - mn; f[o++] = m8 - l8;
    f[o++] = sl; f[o++] = rvar; f[o++] = rmax;
    f[o++] = (sum3 / 64.0) / (sd * sd * sd);
    f[o++] = (sum4 / 64.0) / (sd * sd * sd * sd) - 3.0;
    for (int kk = 0; kk < NFFT; kk++) f[o++] = a[kk];
    for (int kk = 0; kk < NFFT; kk++) f[o++] = b[kk];
    for (int kk = 1; kk < NFFT; kk++) f[o++] = (a[kk] * a[kk] + b[kk] * b[kk]) / e1;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16 || wb[0] != 0x31 || wb[1] != 0x46 || wb[2] != 0x4E || wb[3] != 0x41) {
        fprintf(stderr, "bad weights\n"); return 3;
    }
    int32_t F, Hh, C;
    memcpy(&F, wb + 4, 4); memcpy(&Hh, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (F < 1 || F > MAXF || Hh < 1 || Hh > 1024 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * Hh + Hh + (long)Hh * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * Hh, *W2 = b1 + Hh, *b2 = W2 + (long)Hh * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF];
    float acc[1024], sc[2];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        features(xi, f);
        for (int u = 0; u < Hh; u++) acc[u] = b1[u];
        for (int j = 0; j < F; j++) {
            float z = (float)((f[j] - (double)mu[j]) / (double)sd[j]);
            const float *wr = W1 + (long)j * Hh;
            for (int u = 0; u < Hh; u++) acc[u] += z * wr[u];
        }
        sc[0] = b2[0]; sc[1] = b2[1];
        for (int u = 0; u < Hh; u++) {
            float h = acc[u] > 0.0f ? acc[u] : 0.0f;
            sc[0] += h * W2[(long)u * 2]; sc[1] += h * W2[(long)u * 2 + 1];
        }
        unsigned char best = sc[1] > sc[0] ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```