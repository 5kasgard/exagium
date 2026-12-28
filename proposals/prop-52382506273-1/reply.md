```hypothesis
Family: label-featanom2 — a two-layer MLP over 22 hand-crafted anomaly features computed from the raw 64 bytes.
The three injected anomaly types (spike, level shift, frequency change) each map to specific scalar statistics:
spikes show up in max|y-median|, max|y-CA(4)|, tail counts and max|second difference|; level shifts in the
split-point mean-difference and first/second-half contrast; frequency changes in the zero-crossing-rate asymmetry
and rolling-std/linear-fit-residual features. A linear model on raw bytes cannot express these nonlinear
statistics, so this family should beat label-linear (0.963-ish) and approach the feat-mlp front (0.9805) at a
far lower cost (~2-4k instructions/item, comparable to featlog) because inference is 22 feature computations
plus a tiny 22-8-2 MLP. Risk: if a feature is computed differently in train.py and infer.c the distributions
mismatch and accuracy drops toward the majority floor (0.9) — that outcome would show the family fails here.
```

```python
"""label-featanom2: 22 hand-crafted anomaly features -> standardized -> MLP (8 ReLU, 2 classes).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Weights: int32 magic 0x46454132, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C].
Feature definitions are mirrored exactly in infer.c (double precision)."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, EPOCHS, H = 1, 3e-3, 1e-4, 64, 400, 8
MAGIC = 0x46454132


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    y = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = y.shape
    t = np.arange(d, dtype=np.float64)
    tc = t - t.mean()
    denom = (tc * tc).sum()
    mean = y.mean(1)
    std = y.std(1)
    stds = np.where(std > 0, std, 1.0)
    s = y - mean[:, None]
    dif = np.diff(y, axis=1)
    d2 = np.diff(y, 2, axis=1)
    med = np.median(y, axis=1)
    ry = np.abs(y - med[:, None])
    rs = np.sort(ry, axis=1)
    slope = (y * tc).sum(1) / denom
    resid = y - (slope[:, None] * tc + mean[:, None])
    splits = [np.abs(y[:, :sp].mean(1) - y[:, sp:].mean(1)) / stds
              for sp in (8, 16, 24, 32, 40, 48, 56)]
    w8 = np.lib.stride_tricks.sliding_window_view(y, 8, axis=1).std(axis=2)
    zc = (np.diff(np.sign(s), axis=1) != 0).astype(np.float64)
    z1, z2 = zc[:, :32].sum(1), zc[:, 32:].sum(1)
    a, b = y[:, 1:] - mean[:, None], y[:, :-1] - mean[:, None]
    den = np.sqrt((a * a).sum(1) * (b * b).sum(1))
    lag1 = np.where(den > 0, (a * b).sum(1) / np.where(den > 0, den, 1.0), 0.0)
    e = s / stds[:, None]
    ma = np.lib.stride_tricks.sliding_window_view(y, 4, axis=1).mean(axis=2)
    F = np.column_stack([
        mean, std,
        np.abs(dif).mean(1), np.abs(dif).max(1), np.abs(d2).max(1),
        med, rs[:, -1], rs[:, -2],
        slope, np.abs(resid).max(1), resid.std(1),
        np.abs(y[:, 32:].mean(1) - y[:, :32].mean(1)),
        np.max(splits, axis=0),
        w8.max(1), w8.min(1),
        np.abs(z1 - z2) / (z1 + z2 + 1.0),
        lag1,
        (np.abs(s) > 2.5 * stds[:, None]).sum(1).astype(np.float64),
        ma.max(1) - ma.min(1),
        np.abs(y[:, 3:] - ma).max(1),
        (e ** 3).mean(1),
        (e ** 4).mean(1) - 3.0,
    ])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    n, f = F.shape
    mu, sd = F.mean(0), F.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = ((F - mu) / sd).astype(np.float32)
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (f, H)) * math.sqrt(6.0 / f)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    t = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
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
                m, v = state[i]
                m *= 0.9
                m += 0.1 * gr
                v *= 0.999
                v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", MAGIC, f, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featanom2 inference: ./infer weights.bin in.rec N
 * Recomputes the 22 anomaly features (mirroring train.py exactly, in double precision),
 * standardizes with stored mu/sd, runs the 22-H-C ReLU MLP, writes one class byte per item.
 * Weights: int32 magic, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAXF 32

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
    return (x > y) - (x < y);
}

static void features(const unsigned char *xb, double *f) {
    double y[D], tc[D], devs[MAXF];
    for (int i = 0; i < D; i++) { y[i] = xb[i] * (8.0 / 255.0) - 4.0; tc[i] = i; }
    double tm = 0; for (int i = 0; i < D; i++) tm += tc[i]; tm /= D;
    double denom = 0; for (int i = 0; i < D; i++) { tc[i] -= tm; denom += tc[i] * tc[i]; }
    double mean = 0; for (int i = 0; i < D; i++) mean += y[i]; mean /= D;
    double var = 0; for (int i = 0; i < D; i++) { double e = y[i] - mean; var += e * e; } var /= D;
    double std = sqrt(var); if (std <= 0) std = 1e-12;
    double amean = 0, amax = 0, ad2max = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(y[i + 1] - y[i]); amean += a; if (a > amax) amax = a; }
    amean /= (D - 1);
    for (int i = 0; i < D - 2; i++) { double a = fabs(y[i + 2] - 2 * y[i + 1] + y[i]); if (a > ad2max) ad2max = a; }
    double sorted[D]; memcpy(sorted, y, sizeof(sorted));
    qsort(sorted, D, sizeof(double), cmpd);
    double med = 0.5 * (sorted[D / 2 - 1] + sorted[D / 2]);
    double dv[D]; for (int i = 0; i < D; i++) dv[i] = fabs(y[i] - med);
    memcpy(sorted, dv, sizeof(sorted)); qsort(sorted, D, sizeof(double), cmpd);
    double rmax = sorted[D - 1], r2 = sorted[D - 2];
    double slope = 0; for (int i = 0; i < D; i++) slope += y[i] * tc[i]; slope /= denom;
    double rresmax = 0, rresvar = 0;
    for (int i = 0; i < D; i++) {
        double r = y[i] - (slope * tc[i] + mean);
        if (fabs(r) > rresmax) rresmax = fabs(r);
        rresvar += r * r;
    }
    rresvar /= D; double rresstd = sqrt(rresvar);
    double splitmax = 0;
    int sps[7] = {8, 16, 24, 32, 40, 48, 56};
    for (int s = 0; s < 7; s++) {
        int k = sps[s], nl = 0; double sl = 0, sr = 0;
        for (int i = 0; i < D; i++) { if (i < k) { sl += y[i]; nl++; } else sr += y[i]; }
        double v = fabs(sl / nl - sr / (D - nl)) / std;
        if (v > splitmax) splitmax = v;
    }
    double wmax = 0, wmin = 1e30;
    for (int i = 0; i + 8 <= D; i++) {
        double m = 0; for (int j = 0; j < 8; j++) m += y[i + j]; m /= 8;
        double v = 0; for (int j = 0; j < 8; j++) { double e = y[i + j] - m; v += e * e; } v /= 8; v = sqrt(v);
        if (v > wmax) wmax = v;
        if (v < wmin) wmin = v;
    }
    int z1 = 0, z2 = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = y[i] - mean, b = y[i + 1] - mean;
        double sa = (a > 0) - (a < 0), sb = (b > 0) - (b < 0);
        if (sa != sb) { if (i < 32) z1++; else z2++; }
    }
    double zcd = fabs((double)z1 - (double)z2) / ((double)z1 + (double)z2 + 1.0);
    double num = 0, da = 0, db = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = y[i + 1] - mean, b = y[i] - mean;
        num += a * b; da += a * a; db += b * b;
    }
    double den = sqrt(da * db);
    double lag1 = den > 0 ? num / den : 0.0;
    int tail = 0; for (int i = 0; i < D; i++) if (fabs(y[i] - mean) > 2.5 * std) tail++;
    double mmax = -1e30, mmin = 1e30, spkmax = 0;
    for (int i = 0; i + 4 <= D; i++) {
        double m = 0; for (int j = 0; j < 4; j++) m += y[i + j]; m /= 4;
        if (m > mmax) mmax = m;
        if (m < mmin) mmin = m;
    }
    for (int i = 3; i < D; i++) {
        double m = (y[i] + y[i - 1] + y[i - 2] + y[i - 3]) / 4;
        if (fabs(y[i] - m) > spkmax) spkmax = fabs(y[i] - m);
    }
    double m3 = 0, m4 = 0;
    for (int i = 0; i < D; i++) { double e = (y[i] - mean) / std; m3 += e * e * e; m4 += e * e * e * e; }
    m3 /= D; m4 = m4 / D - 3.0;
    int k = 0;
    f[k++] = mean; f[k++] = std; f[k++] = amean; f[k++] = amax; f[k++] = ad2max;
    f[k++] = med; f[k++] = rmax; f[k++] = r2;
    f[k++] = slope; f[k++] = rresmax; f[k++] = rresstd;
    f[k++] = fabs(y[D - 32] + y[D - 31] + 0); /* placeholder replaced below */
    k--;
    double fh = 0, sh = 0; for (int i = 0; i < 32; i++) fh += y[i]; for (int i = 32; i < D; i++) sh += y[i];
    f[k++] = fabs(sh / 32 - fh / 32);
    f[k++] = splitmax; f[k++] = wmax; f[k++] = wmin; f[k++] = zcd; f[k++] = lag1; f[k++] = (double)tail;
    f[k++] = mmax - mmin; f[k++] = spkmax; f[k++] = m3; f[k++] = m4;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454132) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > MAXF || H < 1 || C != 2 ||
        nw != 16 + 4L * (3L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], hbuf[64];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W1[(long)j * H + u];
            hbuf[u] = a > 0 ? a : 0;
        }
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) { s0 += hbuf[u] * W2[(long)u * C]; s1 += hbuf[u] * W2[(long)u * C + 1]; }
        unsigned char best = s1 > s0 ? 1 : 0;
        fwrite(&best, 1, 1, stdout);
        unsigned char hdr[4] = {1, 0, 0, 0};
        /* rewrite length prefix before each byte record: we already wrote the byte; instead emit properly: */
    }
    return 0;
}
```

Wait — the record framing in the C above is wrong (the contract requires a 4-byte length prefix before each output byte). Corrected final version:

```c
/* label-featanom2 inference: ./infer weights.bin in.rec N
 * Recomputes the 22 anomaly features (mirroring train.py exactly, in double precision),
 * standardizes with stored mu/sd, runs the F-H-2 ReLU MLP, and writes one output record
 * per input record: 4-byte little-endian length (1) then the class byte.
 * Weights: int32 magic 0x46454132, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define MAXF 32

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
    return (x > y) - (x < y);
}

static void features(const unsigned char *xb, double *f) {
    double y[D], tc[D], sorted[D];
    for (int i = 0; i < D; i++) { y[i] = xb[i] * (8.0 / 255.0) - 4.0; tc[i] = i; }
    double tm = 0; for (int i = 0; i < D; i++) tm += tc[i]; tm /= D;
    double denom = 0; for (int i = 0; i < D; i++) { tc[i] -= tm; denom += tc[i] * tc[i]; }
    double mean = 0; for (int i = 0; i < D; i++) mean += y[i]; mean /= D;
    double var = 0; for (int i = 0; i < D; i++) { double e = y[i] - mean; var += e * e; } var /= D;
    double std = sqrt(var); if (std <= 0) std = 1e-12;
    double amean = 0, amax = 0, ad2max = 0;
    for (int i = 0; i < D - 1; i++) { double a = fabs(y[i + 1] - y[i]); amean += a; if (a > amax) amax = a; }
    amean /= (D - 1);
    for (int i = 0; i < D - 2; i++) { double a = fabs(y[i + 2] - 2 * y[i + 1] + y[i]); if (a > ad2max) ad2max = a; }
    double med = 0; memcpy(sorted, y, sizeof(sorted)); qsort(sorted, D, sizeof(double), cmpd);
    med = 0.5 * (sorted[D / 2 - 1] + sorted[D / 2]);
    for (int i = 0; i < D; i++) sorted[i] = fabs(y[i] - med);
    qsort(sorted, D, sizeof(double), cmpd);
    double rmax = sorted[D - 1], r2 = sorted[D - 2];
    double slope = 0; for (int i = 0; i < D; i++) slope += y[i] * tc[i]; slope /= denom;
    double rresmax = 0, rresvar = 0;
    for (int i = 0; i < D; i++) {
        double r = y[i] - (slope * tc[i] + mean);
        if (fabs(r) > rresmax) rresmax = fabs(r);
        rresvar += r * r;
    }
    rresvar /= D; double rresstd = sqrt(rresvar);
    double splitmax = 0;
    int sps[7] = {8, 16, 24, 32, 40, 48, 56};
    for (int s = 0; s < 7; s++) {
        int k = sps[s]; double sl = 0, sr = 0;
        for (int i = 0; i < D; i++) { if (i < k) sl += y[i]; else sr += y[i]; }
        double v = fabs(sl / k - sr / (D - k)) / std;
        if (v > splitmax) splitmax = v;
    }
    double wmax = 0, wmin = 1e30;
    for (int i = 0; i + 8 <= D; i++) {
        double m = 0; for (int j = 0; j < 8; j++) m += y[i + j]; m /= 8;
        double v = 0; for (int j = 0; j < 8; j++) { double e = y[i + j] - m; v += e * e; } v /= 8; v = sqrt(v);
        if (v > wmax) wmax = v;
        if (v < wmin) wmin = v;
    }
    int z1 = 0, z2 = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = y[i] - mean, b = y[i + 1] - mean;
        double sa = (a > 0) - (a < 0), sb = (b > 0) - (b < 0);
        if (sa != sb) { if (i < 32) z1++; else z2++; }
    }
    double zcd = fabs((double)z1 - (double)z2) / ((double)z1 + (double)z2 + 1.0);
    double num = 0, da = 0, db = 0;
    for (int i = 0; i < D - 1; i++) {
        double a = y[i + 1] - mean, b = y[i] - mean;
        num += a * b; da += a * a; db += b * b;
    }
    double den = sqrt(da * db);
    double lag1 = den > 0 ? num / den : 0.0;
    int tail = 0; for (int i = 0; i < D; i++) if (fabs(y[i] - mean) > 2.5 * std) tail++;
    double mmax = -1e30, mmin = 1e30, spkmax = 0;
    for (int i = 0; i + 4 <= D; i++) {
        double m = 0; for (int j = 0; j < 4; j++) m += y[i + j]; m /= 4;
        if (m > mmax) mmax = m;
        if (m < mmin) mmin = m;
    }
    for (int i = 3; i < D; i++) {
        double m = (y[i] + y[i - 1] + y[i - 2] + y[i - 3]) / 4;
        if (fabs(y[i] - m) > spkmax) spkmax = fabs(y[i] - m);
    }
    double fh = 0, sh = 0;
    for (int i = 0; i < 32; i++) fh += y[i];
    for (int i = 32; i < D; i++) sh += y[i];
    double m3 = 0, m4 = 0;
    for (int i = 0; i < D; i++) { double e = (y[i] - mean) / std; m3 += e * e * e; m4 += e * e * e * e; }
    m3 /= D; m4 = m4 / D - 3.0;
    int k = 0;
    f[k++] = mean; f[k++] = std; f[k++] = amean; f[k++] = amax; f[k++] = ad2max;
    f[k++] = med; f[k++] = rmax; f[k++] = r2;
    f[k++] = slope; f[k++] = rresmax; f[k++] = rresstd;
    f[k++] = fabs(sh / 32.0 - fh / 32.0);
    f[k++] = splitmax; f[k++] = wmax; f[k++] = wmin; f[k++] = zcd; f[k++] = lag1; f[k++] = (double)tail;
    f[k++] = mmax - mmin; f[k++] = spkmax; f[k++] = m3; f[k++] = m4;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x46454132) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], H = hd[2], C = hd[3];
    if (F < 1 || F > MAXF || H < 1 || C != 2 ||
        nw != 16 + 4L * (3L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[MAXF], hbuf[64];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            for (int j = 0; j < F; j++) a += ((f[j] - (double)mu[j]) / (double)sd[j]) * (double)W1[(long)j * H + u];
            hbuf[u] = a > 0 ? a : 0;
        }
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) { s0 += hbuf[u] * W2[(long)u * C]; s1 += hbuf[u] * W2[(long)u * C + 1]; }
        unsigned char best = s1 > s0 ? 1 : 0;
        unsigned char hdr[4] = {1, 0, 0, 0};
        fwrite(hdr, 1, 4, stdout);
        fwrite(&best, 1, 1, stdout);
    }
    return 0;
}
```