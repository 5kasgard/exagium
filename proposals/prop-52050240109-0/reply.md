```hypothesis
Family: robust-statistics feature MLP ("anom-rs"). Instead of raw bytes or learned filters, extract 12 deterministic
per-window features that directly match the three injected anomaly types: least-squares detrend, then residual
std, max |residual| (spike), median/MAD outlier score (spike), max sliding split mean-shift (level shift), lag-1
and lag-2 residual autocorrelation plus max second difference (frequency change), plus coarse stats (mean, std,
slope, first-diff ratio, range). Train a small standardized-input ReLU MLP (12-16-2) on these features with Adam.
Why: prior feature families (anofeat 0.9750, anomfeat 0.9780) show hand stats beat raw-byte models here, and
inference is O(d) plus one 64-element median, so cost should sit near 3-6k instructions/item — cheaper than
anofeat at comparable or better accuracy than label-linear (0.9595). Failure signal: dev accuracy <= 0.9595, or
accuracy >= label-linear but cost per item not below ~8800.
```

```python
"""Robust-statistics feature MLP for the anomaly task (family anom-rs).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
12 hand features per 64-byte window (detrend residual stats, MAD outlier score, split mean-shift,
autocorrelations, second-difference max, coarse stats), standardized, then ReLU MLP 12-16-2, Adam.
Weights: int32 magic 0x41464D31, F=12, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, struct, sys

import numpy as np

SEED, H, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 16, 3e-3, 1e-4, 64, 600000, 100
F, MAGIC = 12, 0x41464D31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    Xf = X.astype(np.float64)
    mean = Xf.mean(1)
    std = Xf.std(1)
    tm = t.mean()
    tc = ((t - tm) ** 2).sum()
    slope = ((Xf - mean[:, None]) * (t - tm)).sum(1) / tc
    a = mean - slope * tm
    r = Xf - (a[:, None] + slope[:, None] * t)
    rstd = r.std(1) + 1e-9
    f0 = mean
    f1 = std
    f2 = slope
    f3 = rstd
    f4 = np.abs(r).max(1) / rstd
    med = np.median(r, 1)
    mad = np.median(np.abs(r - med[:, None]), 1) * 1.4826 + 1e-9
    f5 = np.abs(r - med[:, None]).max(1) / mad
    P = np.cumsum(r, 1)
    tot = P[:, -1]
    s = np.arange(8, d - 8)
    left = P[:, s - 1] / s
    right = (tot[:, None] - P[:, s - 1]) / (d - s)
    f6 = np.abs(left - right).max(1) / rstd
    rs2 = (r ** 2).sum(1)
    f7 = (r[:, :-1] * r[:, 1:]).sum(1) / rs2 + 1e-12
    f8 = (r[:, :-2] * r[:, 2:]).sum(1) / rs2 + 1e-12
    f9 = np.abs(np.diff(r, 2, axis=1)).max(1) / rstd
    d1 = np.diff(Xf, 1, axis=1)
    f10 = d1.std(1) / (std + 1e-9)
    f11 = Xf.max(1) - Xf.min(1)
    return np.stack([f0, f1, f2, f3, f4, f5, f6, f7, f8, f9, f10, f11], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Fv = features(X)
    mu = Fv.mean(0)
    sd = Fv.std(0)
    sd[sd == 0] = 1.0
    Z = np.clip((Fv - mu) / sd, -8.0, 8.0).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W1 = (rng.uniform(-1, 1, (k, H)) * math.sqrt(6.0 / k)).astype(np.float32)
    b1 = np.zeros(H, np.float32)
    W2 = (rng.uniform(-1, 1, (H, C)) * math.sqrt(6.0 / H)).astype(np.float32)
    b2 = np.zeros(C, np.float32)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    tstep = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for st in range(0, n, BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ W1 + b1
            hact = np.maximum(S, 0)
            Sc = hact @ W2 + b2
            Sc = Sc - Sc.max(axis=1, keepdims=True)
            P = np.exp(Sc)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gh = (g @ W2.T) * (S > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hact.T @ g + L2 * W2, g.sum(0)]
            tstep += 1
            for i, (p, gr) in enumerate(zip(params, grads)):
                m, v = state[i]
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<4i", MAGIC, F, H, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W1.astype("<f4").tobytes() + b1.astype("<f4").tobytes()
    out += W2.astype("<f4").tobytes() + b2.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anom-rs: robust-statistics feature MLP. ./infer weights.bin in.rec N
 * 12 features per 64-byte window (must match train.py exactly), standardized, 12-H-2 ReLU MLP, argmax.
 * Weights: int32 magic 0x41464D31, F, H, C; float32 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>

#define D 64
#define F 12
#define MAGIC 0x41464D31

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

/* sorts v (length D, even) and returns the numpy-style median */
static double median64(double *v) {
    qsort(v, D, sizeof(double), cmpd);
    return 0.5 * (v[D / 2 - 1] + v[D / 2]);
}

static void features(const unsigned char *xb, double *f) {
    double x[D], r[D], mean = 0.0, var = 0.0, tc = 0.0, tb = 0.0, slope, a;
    double rmean = 0.0, rvar = 0.0, rstd, rs2 = 0.0, med, mad, mx, c1 = 0.0, c2 = 0.0;
    double dmean = 0.0, dvar = 0.0, mn, mxx, std;
    double tmp[D], dd[D - 1], P[D];
    int i, s;
    for (i = 0; i < D; i++) { x[i] = (double)xb[i]; mean += x[i]; }
    mean /= D;
    for (i = 0; i < D; i++) var += (x[i] - mean) * (x[i] - mean);
    std = sqrt(var / D);
    for (i = 0; i < D; i++) { double dt = (double)i - 31.5; tc += dt * dt; tb += dt * (x[i] - mean); }
    slope = tb / tc; a = mean - slope * 31.5;
    for (i = 0; i < D; i++) { r[i] = x[i] - a - slope * i; rs2 += r[i] * r[i]; rmean += r[i]; }
    rmean /= D;
    for (i = 0; i < D; i++) rvar += (r[i] - rmean) * (r[i] - rmean);
    rstd = sqrt(rvar / D) + 1e-9;
    f[0] = mean; f[1] = std; f[2] = slope; f[3] = rstd;
    mx = 0.0;
    for (i = 0; i < D; i++) { double v = fabs(r[i]); if (v > mx) mx = v; }
    f[4] = mx / rstd;
    for (i = 0; i < D; i++) tmp[i] = r[i];
    med = median64(tmp);
    for (i = 0; i < D; i++) tmp[i] = fabs(r[i] - med);
    mad = median64(tmp) * 1.4826 + 1e-9;
    mx = 0.0;
    for (i = 0; i < D; i++) { double v = fabs(r[i] - med); if (v > mx) mx = v; }
    f[5] = mx / mad;
    P[0] = r[0];
    for (i = 1; i < D; i++) P[i] = P[i - 1] + r[i];
    mx = 0.0;
    for (s = 8; s <= D - 9; s++) {
        double l = P[s - 1] / s, rr = (P[D - 1] - P[s - 1]) / (D - s);
        double v = fabs(l - rr); if (v > mx) mx = v;
    }
    f[6] = mx / rstd;
    for (i = 0; i < D - 1; i++) c1 += r[i] * r[i + 1];
    for (i = 0; i < D - 2; i++) c2 += r[i] * r[i + 2];
    f[7] = c1 / rs2 + 1e-12;
    f[8] = c2 / rs2 + 1e-12;
    mx = 0.0;
    for (i = 0; i < D - 2; i++) { double v = fabs(r[i + 2] - 2.0 * r[i + 1] + r[i]); if (v > mx) mx = v; }
    f[9] = mx / rstd;
    for (i = 0; i < D - 1; i++) { dd[i] = x[i + 1] - x[i]; dmean += dd[i]; }
    dmean /= (D - 1);
    for (i = 0; i < D - 1; i++) dvar += (dd[i] - dmean) * (dd[i] - dmean);
    f[10] = sqrt(dvar / (D - 1)) / (std + 1e-9);
    mn = mxx = x[0];
    for (i = 1; i < D; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mxx) mxx = x[i]; }
    f[11] = mxx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != MAGIC) { fprintf(stderr, "bad weights\n"); return 3; }
    int Fh = hd[1], H = hd[2], C = hd[3];
    if (Fh != F || H < 1 || H > 4096 || C != 2 ||
        nw != 16 + 4L * (2L * F + (long)F * H + H + (long)H * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W1 = sd + F, *b1 = W1 + (long)F * H, *W2 = b1 + H, *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[F], h[H];
    float s[2];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, f);
        for (int u = 0; u < H; u++) h[u] = (double)b1[u];
        for (int j = 0; j < F; j++) {
            double z = sd[j] != 0.0f ? (f[j] - (double)mu[j]) / (double)sd[j] : 0.0;
            if (z > 8.0) z = 8.0; else if (z < -8.0) z = -8.0;
            for (int u = 0; u < H; u++) h[u] += z * (double)W1[(long)j * H + u];
        }
        for (int u = 0; u < H; u++) if (h[u] < 0.0) h[u] = 0.0;
        for (int c = 0; c < C; c++) {
            double acc = (double)b2[c];
            for (int u = 0; u < H; u++) acc += h[u] * (double)W2[(long)u * C + c];
            s[c] = (float)acc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```