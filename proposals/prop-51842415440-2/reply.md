```hypothesis
Family: label-sigfeat — a handcrafted signal-statistics feature extractor (per-window z-max, max
first-difference ratio, best cumulative split-point mean jump, per-frequency Goertzel powers with
split-half log-ratios, dominant-frequency index, post-fit residual z-max, high-frequency energy
share) feeding a class-weighted logistic regression with a tuned decision threshold.
Why: the three anomaly types (spike, level shift, frequency change) each map almost directly onto
one feature group (maxabs-z / split-jump / split-half spectral ratio), so a 13-dim linear model on
them should separate far better than 64-byte-z-score linear, at ~100x lower infer cost (no 64x256
table lookups; a few sin/cos per window).
Falsified if: dev accuracy <= label-linear's dev accuracy, or byte-identical retraining fails
(all steps are fixed-seed numpy, so this should not happen).
Settings (class weights, threshold) chosen on the card's tuning split (last 20% of train.in),
then retrained on all of train.
```

```python
"""label-sigfeat: handcrafted per-window signal statistics + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (13, float64, computed identically in infer.c):
  0 max|z| of samples               1 max|d1|/sd(d1)                2 best split-point mean jump / sd
  3..9 |log(P2/P1)| for k=1..7 (split-half Goertzel power ratio)   10 argmax_k full-window power
  11 max|resid z| after removing dominant sinusoid  12 high-frequency energy share (k=5..7)
Weights: int32 magic 0x31464753, nf, 0, 0; then float32 mean[nf], sd[nf], W[nf], bias (bias already
includes the tuned threshold). Predict 1 iff w.q(f) + b > 0."""
import json, math, struct, sys

import numpy as np

SEED = 1
CWS = [2.0, 4.0, 6.0, 8.0, 9.0, 10.0, 12.0, 15.0]
EPOCHS, LR, L2 = 4000, 0.3, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    x = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = x.shape[0]
    mu = x.mean(1, keepdims=True)
    xc = x - mu
    sd = np.sqrt((xc * xc).mean(1, keepdims=True)) + 1e-9
    z = xc / sd
    f0 = np.abs(z).max(1)
    d1 = np.diff(x, axis=1)
    sd1 = np.sqrt(((d1 - d1.mean(1, keepdims=True)) ** 2).mean(1, keepdims=True)) + 1e-12
    f1 = np.abs(d1 / sd1).max(1)
    cs = np.cumsum(x, axis=1)
    tot = cs[:, -1:]
    idx = np.arange(1, x.shape[1])
    left = cs[:, :-1] / idx
    right = (tot - cs[:, :-1]) / (x.shape[1] - idx)
    f2 = np.abs(left - right).max(1) / sd[:, 0]
    m = x.shape[1]
    iax = np.arange(m)
    ang = 2.0 * np.pi * np.arange(1, 8) / m
    cos = np.cos(np.outer(iax, ang))
    sin = np.sin(np.outer(iax, ang))
    A = x @ cos
    B = x @ sin
    p = A * A + B * B + 1e-12
    h = m // 2
    A1 = x[:, :h] @ cos[:h]
    B1 = x[:, :h] @ sin[:h]
    A2 = x[:, h:] @ cos[h:]
    B2 = x[:, h:] @ sin[h:]
    p1 = A1 * A1 + B1 * B1 + 1e-12
    p2 = A2 * A2 + B2 * B2 + 1e-12
    f3_9 = np.abs(np.log(p2 / p1))
    kk = np.argmax(p, 1)
    f10 = kk.astype(np.float64)
    Ag = A[np.arange(n), kk]
    Bg = B[np.arange(n), kk]
    fit = Ag[:, None] * cos.T[kk] + Bg[:, None] * sin.T[kk]
    resid = x - mu - fit
    sdr = np.sqrt((resid * resid).mean(1, keepdims=True)) + 1e-12
    f11 = (np.abs(resid) / sdr).max(1)
    f12 = p[:, 4:].sum(1) / (p.sum(1) + 1e-12)
    return np.stack([f0, f1, f2, *f3_9.T, f10, f11, f12], axis=1)


def fit_logistic(F, y, cw, rng):
    n, k = F.shape
    W = np.zeros(k)
    b = 0.0
    w = np.where(y == 1, cw, 1.0)
    sw = w.sum()
    for _ in range(EPOCHS):
        s = F @ W + b
        pr = 1.0 / (1.0 + np.exp(-s))
        g = (pr - y) * w
        gw = (F.T @ g) / sw + L2 * W
        gb = g.sum() / sw
        W -= LR * gw
        b -= LR * gb
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = feats(X)
    mu = F.mean(0)
    sd = F.std(0)
    sd[sd < 1e-9] = 1.0
    Fs = (F - mu) / sd
    n = len(Fs)
    cut = n - n // 5  # tuning split: last 20% of train.in, file order
    tr, tu = slice(0, cut), slice(cut, n)
    best, bcw = -1.0, CWS[0]
    for cw in CWS:
        W, b = fit_logistic(Fs[tr], y[tr], cw, None)
        s = Fs[tu] @ W + b
        acc = ((s > 0.0).astype(np.float64) == y[tu]).mean()
        if acc > best + 1e-12:
            best, bcw = acc, cw
    W, b = fit_logistic(Fs, y, bcw, None)
    s = Fs @ W + b
    grid = np.unique(np.round(np.quantile(s, np.linspace(0.001, 0.999, 999)), 6))
    accs = [((s > t).astype(np.float64) == y).mean() for t in grid]
    thr = float(grid[int(np.argmax(accs))])
    b -= thr
    out = struct.pack("<4i", 0x31464753, Fs.shape[1], 0, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + np.array([b], np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-sigfeat: ./infer weights.bin in.rec N
 * Features computed in double, identical recipe to train.py (see there). Weights: int32 magic
 * 0x31464753, nf, 0, 0; float32 mean[nf], sd[nf], W[nf], bias. Output: one byte per record, 0 or 1. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NK 7
#define NF 13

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
    int32_t magic; int nf;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4);
    if (magic != 0x31464753 || nf != NF || nw != 16 + 4L * (3 * (long)nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 16), *sd = mu + nf, *W = sd + nf;
    float bias; memcpy(&bias, W + nf, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[NF];
    double cosT[D][NK], sinT[D][NK];
    for (int i = 0; i < D; i++)
        for (int kk = 0; kk < NK; kk++) {
            double a = 2.0 * M_PI * (kk + 1) * i / D;
            cosT[i][kk] = cos(a); sinT[i][kk] = sin(a);
        }
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        double v[D];
        double s = 0.0;
        for (int j = 0; j < D; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; s += v[j]; }
        double m = s / D, ss = 0.0;
        for (int j = 0; j < D; j++) { v[j] -= m; ss += v[j] * v[j]; }
        double sdv = sqrt(ss / D) + 1e-9;
        double zmax = 0.0;
        for (int j = 0; j < D; j++) { double z = fabs(v[j]) / sdv; if (z > zmax) zmax = z; }
        double d1[D - 1], dm = 0.0, ds = 0.0;
        for (int j = 0; j < D - 1; j++) { d1[j] = v[j + 1] - v[j]; dm += d1[j]; }
        dm /= (D - 1);
        for (int j = 0; j < D - 1; j++) { double e = d1[j] - dm; ds += e * e; }
        double sd1 = sqrt(ds / (D - 1)) + 1e-12;
        double dr = 0.0;
        for (int j = 0; j < D - 1; j++) { double r = fabs(d1[j]) / sd1; if (r > dr) dr = r; }
        double cs = 0.0, tot = 0.0, jump = 0.0;
        for (int j = 0; j < D; j++) tot += v[j];
        for (int j = 0; j < D - 1; j++) {
            cs += v[j];
            double L = cs / (j + 1), R = (tot - cs) / (D - j - 1);
            double q = fabs(L - R) / sdv;
            if (q > jump) jump = q;
        }
        double A[NK], B[NK], P1[NK], P2[NK], p[NK], ptot = 0.0;
        int kkbest = 0;
        for (int kk = 0; kk < NK; kk++) {
            double a = 0, b = 0, a1 = 0, b1 = 0, a2 = 0, b2 = 0;
            for (int j = 0; j < D; j++) {
                a += v[j] * cosT[j][kk]; b += v[j] * sinT[j][kk];
                if (j < D / 2) { a1 += v[j] * cosT[j][kk]; b1 += v[j] * sinT[j][kk]; }
                else { a2 += v[j] * cosT[j][kk]; b2 += v[j] * sinT[j][kk]; }
            }
            A[kk] = a; B[kk] = b;
            p[kk] = a * a + b * b + 1e-12;
            P1[kk] = a1 * a1 + b1 * b1 + 1e-12;
            P2[kk] = a2 * a2 + b2 * b2 + 1e-12;
            ptot += p[kk];
            if (p[kk] > p[kkbest]) kkbest = kk;
        }
        /* residual after removing dominant sinusoid */
        double rs = 0.0, rmax = 0.0;
        for (int j = 0; j < D; j++) {
            double fit = A[kkbest] * cosT[j][kkbest] + B[kkbest] * sinT[j][kkbest];
            rs += (v[j] - fit) * (v[j] - fit);
        }
        double sdr = sqrt(rs / D) + 1e-12;
        for (int j = 0; j < D; j++) {
            double fit = A[kkbest] * cosT[j][kkbest] + B[kkbest] * sinT[j][kkbest];
            double r = fabs(v[j] - fit) / sdr;
            if (r > rmax) rmax = r;
        }
        double hf = 0.0;
        for (int kk = 4; kk < NK; kk++) hf += p[kk];
        hf /= (ptot + 1e-12);
        f[0] = zmax; f[1] = dr; f[2] = jump;
        for (int kk = 0; kk < NK; kk++) f[3 + kk] = fabs(log(P2[kk] / P1[kk]));
        f[10] = (double)kkbest; f[11] = rmax; f[12] = hf;
        double sc = (double)bias;
        for (int j = 0; j < NF; j++)
            sc += (double)W[j] * ((f[j] - (double)mu[j]) / ((double)sd[j] < 1e-9 ? 1.0 : (double)sd[j]));
        unsigned char out = sc > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```