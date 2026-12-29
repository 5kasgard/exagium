```hypothesis
Family: label-featstat — a fixed bank of 21 hand-crafted statistical/spectral features of the dequantized
64-sample window (level, spread, linear-trend slope and residual stats, first/second-difference stats, six
Goertzel magnitudes at frequencies 1..6, a prefix/suffix level-shift scan, half-window contrast, skewness,
kurtosis, and outlier counts at 3 s.d. of raw and detrended series) feeding a small deterministic ReLU MLP
(12 hidden units) trained full-batch with Adam. The three anomaly types map directly onto single features
(spike -> rmax/cnt3, level shift -> L/halfdiff, frequency change -> Goertzel mags / second-difference std),
so a tiny classifier on them should beat raw-byte linear tables while inference stays a few thousand
instructions per item. Failure mode: if the dev accuracy does not exceed label-linear (or the cheap
threshold-tuned margin does not help recall), the feature bank is missing whatever separates the classes.
```

```python
"""label-featstat: 21 hand-crafted window statistics + 12-unit ReLU MLP for the anomaly task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 7, single thread)
Features are computed on the dequantized doubles x = byte*8/255 - 4. Settings (epochs, hidden size,
decision threshold) are chosen on the tuning split (last 20% of train.in, file order); final model is
retrained on all of train. Weights file: int32 magic 0x31464541, F, H, C; then float64 mu[F], sd[F],
W1[F][H], b1[H], W2[H][C], b2[C]."""
import json, math, os, struct, sys

for _v in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "NUMEXPR_NUM_THREADS"):
    os.environ[_v] = "1"
import numpy as np

SEED, H, EPOCHS, LR, L2 = 7, 12, 1200, 0.01, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, d = X.shape
    t = np.arange(d, dtype=np.float64)
    tc = t - (d - 1) / 2.0
    vt = (tc * tc).mean()
    mean = X.mean(1)
    xm = X - mean[:, None]
    std = np.sqrt((xm * xm).mean(1))
    stdg = np.where(std > 0, std, 1.0)
    slope = (xm * tc).mean(1) / vt
    r = xm - slope[:, None] * tc
    rstd = np.sqrt((r * r).mean(1))
    rstdg = np.where(rstd > 0, rstd, 1.0)
    d1 = np.diff(X, axis=1)
    d2 = np.diff(X, n=2, axis=1)
    F = [mean, std, slope, rstd, np.abs(r).max(1),
         np.abs(d1).mean(1), np.abs(d1).max(1), np.abs(xm).max(1)]
    ang = 2.0 * np.pi * np.outer(np.arange(1, 7), t) / d
    for k in range(6):
        a = (X * np.cos(ang[k])).sum(1)
        b = (X * np.sin(ang[k])).sum(1)
        F.append(np.hypot(a, b) / (d / 2.0))
    F.append(np.sqrt((d2 * d2).mean(1)))
    cs = np.cumsum(X, axis=1)
    tot = cs[:, -1]
    L = np.zeros(n)
    for s in (8, 16, 24, 32, 40, 48, 56):
        pre = cs[:, s - 1] / s
        suf = (tot - cs[:, s - 1]) / (d - s)
        L = np.maximum(L, np.abs(pre - suf))
    F.append(L)
    F.append(X[:, -8:].mean(1) - X[:, :8].mean(1))
    F.append((xm ** 3).mean(1) / stdg ** 3)
    F.append((xm ** 4).mean(1) / stdg ** 4 - 3.0)
    F.append((np.abs(r) > 3.0 * rstdg[:, None] + 1e-12).sum(1).astype(np.float64))
    F.append((np.abs(xm) > 3.0 * stdg[:, None] + 1e-12).sum(1).astype(np.float64))
    return np.stack(F, axis=1)


def fit(Xf, y, epochs):
    mu = Xf.mean(0)
    sd = Xf.std(0)
    sd = np.where(sd > 0, sd, 1.0)
    Z = (Xf - mu) / sd
    n, Fd = Z.shape
    C = 2
    rng = np.random.default_rng(SEED)
    W1 = rng.normal(0.0, math.sqrt(2.0 / Fd), (Fd, H))
    b1 = np.zeros(H)
    W2 = rng.normal(0.0, math.sqrt(2.0 / H), (H, C))
    b2 = np.zeros(C)
    p = [W1, b1, W2, b2]
    m = [np.zeros_like(q) for q in p]
    v = [np.zeros_like(q) for q in p]
    Y = np.eye(C)[y]
    for it in range(1, epochs + 1):
        a = Z @ W1 + b1
        h = np.maximum(a, 0.0)
        s = h @ W2 + b2
        s = s - s.max(1, keepdims=True)
        P = np.exp(s)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW2 = h.T @ G + L2 * W2
        gb2 = G.sum(0)
        gh = (G @ W2.T) * (a > 0)
        gW1 = Z.T @ gh + L2 * W1
        gb1 = gh.sum(0)
        grads = [gW1, gb1, gW2, gb2]
        for i in range(4):
            m[i] *= 0.9
            m[i] += 0.1 * grads[i]
            v[i] *= 0.999
            v[i] += 0.001 * grads[i] * grads[i]
            p[i] -= LR * (m[i] / (1 - 0.9 ** it)) / (np.sqrt(v[i] / (1 - 0.999 ** it)) + 1e-8)
    return mu, sd, W1, b1, W2, b2


def main():
    card = json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    cut = n * 4 // 5
    Xf = feats(Xb)
    mu, sd, W1, b1, W2, b2 = fit(Xf[:cut], y[:cut], EPOCHS)
    Z = (Xf[cut:] - mu) / sd
    h = np.maximum(Z @ W1 + b1, 0.0)
    sc = h @ W2 + b2
    marg = sc[:, 1] - sc[:, 0]
    best, thr = -1.0, 0.0
    for th in np.arange(-1.0, 1.0001, 0.05):
        acc = (((marg > th).astype(np.int64)) == y[cut:]).mean()
        if acc > best:
            best, thr = acc, float(th)
    mu, sd, W1, b1, W2, b2 = fit(Xf, y, EPOCHS)
    b2[0] += thr / 2.0
    b2[1] -= thr / 2.0
    Fd = Xf.shape[1]
    out = struct.pack("<4i", 0x31464541, Fd, H, 2)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W1.astype("<f8").tobytes() + b1.astype("<f8").tobytes()
    out += W2.astype("<f8").tobytes() + b2.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-featstat inference: ./infer weights.bin in.rec N
 * Recomputes the 21 window features in double, normalizes, applies the 12-unit ReLU MLP, argmax.
 * Weights file: int32 magic 0x31464541, F, H, C; float64 mu[F], sd[F], W1[F][H], b1[H], W2[H][C], b2[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <math.h>
#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, F, H, C;
    memcpy(&mg, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&H, wb + 8, 4); memcpy(&C, wb + 12, 4);
    if (mg != 0x31464541 || F < 1 || H < 1 || C != 2 || F != 21) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 8L * (2L * F + (long)F * H + H + (long)H * C + C)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const double *mu = (const double *)(wb + 16);
    const double *sd = mu + F;
    const double *W1 = sd + F;
    const double *b1 = W1 + (long)F * H;
    const double *W2 = b1 + H;
    const double *b2 = W2 + (long)H * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double fr[21], hbuf[64];
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double X[64], xm[64], r[64];
        for (int j = 0; j < 64; j++) X[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double mean = 0.0;
        for (int j = 0; j < 64; j++) mean += X[j];
        mean /= 64.0;
        double m2 = 0.0, m3 = 0.0, m4 = 0.0, amax = 0.0;
        for (int j = 0; j < 64; j++) {
            xm[j] = X[j] - mean;
            double a = xm[j] * xm[j];
            m2 += a; m3 += a * xm[j]; m4 += a * a;
            if (fabs(xm[j]) > amax) amax = fabs(xm[j]);
        }
        m2 /= 64.0; m3 /= 64.0; m4 /= 64.0;
        double std = sqrt(m2), stdg = std > 0 ? std : 1.0;
        double tc2m = 341.25; /* mean of (t-31.5)^2 over t=0..63 */
        double slope = 0.0;
        for (int j = 0; j < 64; j++) slope += xm[j] * (j - 31.5);
        slope /= 64.0 * tc2m;
        double rs2 = 0.0, rmax = 0.0;
        for (int j = 0; j < 64; j++) {
            r[j] = xm[j] - slope * (j - 31.5);
            rs2 += r[j] * r[j];
            if (fabs(r[j]) > rmax) rmax = fabs(r[j]);
        }
        rs2 /= 64.0;
        double rstd = sqrt(rs2), rstdg = rstd > 0 ? rstd : 1.0;
        double mad = 0.0, dmax = 0.0;
        for (int j = 0; j < 63; j++) {
            double dd = X[j + 1] - X[j];
            double ad = fabs(dd);
            mad += ad;
            if (ad > dmax) dmax = ad;
        }
        mad /= 63.0;
        double d2s = 0.0;
        for (int j = 0; j < 62; j++) {
            double dd = X[j + 2] - 2.0 * X[j + 1] + X[j];
            d2s += dd * dd;
        }
        double hfd = sqrt(d2s / 62.0);
        int fi = 0;
        fr[fi++] = mean; fr[fi++] = std; fr[fi++] = slope; fr[fi++] = rstd; fr[fi++] = rmax;
        fr[fi++] = mad; fr[fi++] = dmax; fr[fi++] = amax;
        for (int kk = 1; kk <= 6; kk++) {
            double a = 0.0, b = 0.0, w = 2.0 * M_PI * kk / 64.0;
            for (int j = 0; j < 64; j++) {
                a += X[j] * cos(w * j);
                b += X[j] * sin(w * j);
            }
            fr[fi++] = sqrt(a * a + b * b) / 32.0;
        }
        fr[fi++] = hfd;
        double cs[64], L = 0.0;
        cs[0] = X[0];
        for (int j = 1; j < 64; j++) cs[j] = cs[j - 1] + X[j];
        double tot = cs[63];
        for (int s = 8; s <= 56; s += 8) {
            double pre = cs[s - 1] / s, suf = (tot - cs[s - 1]) / (64 - s);
            if (fabs(pre - suf) > L) L = fabs(pre - suf);
        }
        fr[fi++] = L;
        double f8 = 0.0, l8 = 0.0;
        for (int j = 0; j < 8; j++) { f8 += X[j]; l8 += X[56 + j]; }
        fr[fi++] = l8 / 8.0 - f8 / 8.0;
        fr[fi++] = m3 / (stdg * stdg * stdg);
        fr[fi++] = m4 / (stdg * stdg * stdg * stdg) - 3.0;
        int c3 = 0, c3m = 0;
        for (int j = 0; j < 64; j++) {
            if (fabs(r[j]) > 3.0 * rstdg + 1e-12) c3++;
            if (fabs(xm[j]) > 3.0 * stdg + 1e-12) c3m++;
        }
        fr[fi++] = (double)c3;
        fr[fi++] = (double)c3m;
        for (int j = 0; j < F; j++) fr[j] = (fr[j] - mu[j]) / sd[j];
        double s0 = b2[0], s1 = b2[1];
        for (int u = 0; u < H; u++) {
            double a = b1[u];
            const double *wr = W1 + (long)u * F;
            for (int j = 0; j < F; j++) a += fr[j] * wr[j];
            double hh = a > 0.0 ? a : 0.0;
            hbuf[u] = hh;
            s0 += hh * W2[(long)u * C];
            s1 += hh * W2[(long)u * C + 1];
        }
        best = s1 > s0 ? 1 : 0;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```