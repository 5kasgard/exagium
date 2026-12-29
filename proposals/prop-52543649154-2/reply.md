```hypothesis
Family: label-spectime — a two-half spectral + robust time-domain feature detector with a weighted
logistic head. The three anomaly types are physically separable: spikes give huge per-position z-scores,
level shifts move half-window means, and frequency changes redistribute DFT energy between the first and
second half of the window. So I compute per-position normal-class mu/sd (learned from train), ~10 robust
time features on z, and Goertzel magnitudes at 10 low frequencies over each half, then standardize and fit
a class-weighted logistic model with a threshold tuned on the card's tuning split (last 20%). Everything is
a few thousand multiply-adds per item, so it should sit near the cheap end of the front (spec: 0.981 @ 7860)
while beating label-linear's table argmax. Failure signal: if dev accuracy stays <= ~0.97 or does not beat
label-linear, the hand features are missing the anomaly modes and the family should be dropped.
```

```python
"""label-spectime: per-position robust z + half-window Goertzel spectra + weighted logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Hyperparameters (class weight, decision threshold) chosen on the card's tuning split = last 20% of
train.in in file order; final model retrained on all of train with the chosen settings.
Weights: int32 magic 0x414E4F31, d, F, nf; then float64 mu[d], sd[d], cs[F*(d/2)], sn[F*(d/2)],
fmu[nf], fsd[nf], W[nf], b, tau."""
import json, math, struct, sys

import numpy as np

SEED = 1
F = 10                 # Goertzel frequencies, k = 1..F cycles per 64-sample window
WPOS_GRID = (3.0, 5.0, 8.0)
ITERS, LR, L2 = 3000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb, mu, sd, cs, sn, d, F):
    X = (Xb.astype(np.float64) / 255.0) * 8.0 - 4.0
    Z = (X - mu) / sd
    n = len(Z)
    hl = d // 2
    dz = np.diff(Z, axis=1)
    dz2 = np.diff(Z, 2, axis=1)
    pad = np.concatenate([np.zeros((n, 1)), np.cumsum(Z, axis=1)], axis=1)
    mov = (pad[:, 8:] - pad[:, :-8]) / 8.0
    a1 = Z[:, :hl] @ cs.T
    b1 = Z[:, :hl] @ sn.T
    a2 = Z[:, hl:] @ cs.T
    b2 = Z[:, hl:] @ sn.T
    m1 = np.hypot(a1, b1)
    m2 = np.hypot(a2, b2)
    lr = np.log((m2 + 1e-9) / (m1 + 1e-9))
    cols = [
        np.abs(Z).max(1),
        np.abs(Z).mean(1),
        (Z > 4.0).sum(1).astype(np.float64),
        Z.std(1),
        np.abs(dz).max(1),
        np.abs(Z[:, -16:].mean(1) - Z[:, :16].mean(1)),
        np.abs(mov).max(1),
        np.abs(Z[:, hl:].mean(1) - Z[:, :hl].mean(1)),
        np.abs(dz).mean(1),
        np.abs(dz2).max(1),
    ]
    cols += [m1[:, k] for k in range(F)] + [m2[:, k] for k in range(F)]
    cols += [np.abs(lr).max(1),
             np.log(m2.sum(1) + 1e-9) - np.log(m1.sum(1) + 1e-9)]
    return np.stack(cols, axis=1)


def fit_logistic(P, y, wpos):
    n, k = P.shape
    w = np.zeros(k)
    b = 0.0
    m = np.zeros(k); v = np.zeros(k); mb = vb = 0.0
    yw = np.where(y == 1, wpos, 1.0)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(P @ w + b)))
        g = yw * (p - y)
        gw = P.T @ g / n + L2 * w
        gb = g.mean()
        m = 0.9 * m + 0.1 * gw; v = 0.999 * v + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def best_tau(s, y):
    order = np.argsort(s, kind="stable")
    ss, yy = s[order], y[order]
    csum = np.cumsum(yy)
    tot = csum[-1]
    n = len(y)
    best_acc, best_t = tot / n, -1e18          # tau = -inf: all predicted 1
    for i in range(n):                          # tau = ss[i]: predict 1 iff s > tau
        tp = tot - csum[i]
        tn = (i + 1) - csum[i]
        acc = (tp + tn) / n
        if acc > best_acc + 1e-15:
            best_acc, best_t = acc, float(ss[i])
    return best_t


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    n = len(y)
    hl = d // 2

    normals = (Xb[y == 0].astype(np.float64) / 255.0) * 8.0 - 4.0
    mu = normals.mean(0)
    sd = normals.std(0)
    sd[sd < 1e-6] = 1e-6

    t = np.arange(hl)
    omega = 2.0 * np.pi * np.arange(1, F + 1) / d
    cs = np.cos(omega[:, None] * t[None, :])
    sn = np.sin(omega[:, None] * t[None, :])

    # ---- tuning split: last 20% of train.in in file order ----
    ntr = n - n // 5
    Phitr = features(Xb[:ntr], mu, sd, cs, sn, d, F)
    ytr = y[:ntr]
    fmu, fsd = Phitr.mean(0), Phitr.std(0)
    fsd[fsd < 1e-9] = 1.0
    Ptr = (Phitr - fmu) / fsd
    Pval = (features(Xb[ntr:], mu, sd, cs, sn, d, F) - fmu) / fsd
    yval = y[ntr:]

    best = (-1.0, WPOS_GRID[0], 0.0)
    for wpos in WPOS_GRID:
        w, b = fit_logistic(Ptr, ytr, wpos)
        s = Pval @ w + b
        tau = best_tau(s, yval)
        acc = float(((s > tau).astype(np.int64) == yval).mean())
        if acc > best[0] + 1e-15:
            best = (acc, wpos, tau)
    _, wpos, tau = best

    # ---- final model on all of train with the chosen settings ----
    Phiall = features(Xb, mu, sd, cs, sn, d, F)
    fmu, fsd = Phiall.mean(0), Phiall.std(0)
    fsd[fsd < 1e-9] = 1.0
    Pall = (Phiall - fmu) / fsd
    w, b = fit_logistic(Pall, y, wpos)
    nf = Pall.shape[1]

    out = struct.pack("<4i", 0x414E4F31, d, F, nf)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += cs.astype("<f8").tobytes() + sn.astype("<f8").tobytes()
    out += fmu.astype("<f8").tobytes() + fsd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<2d", float(b), float(tau))
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-spectime: ./infer weights.bin in.rec N
 * Reads weights written by train.py (magic 0x414E4F31), recomputes the same robust time and
 * half-window Goertzel features, applies the standardized logistic score, thresholds at tau. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x414E4F31) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], nf = hd[3];
    if (d < 2 || d > 4096 || (d & 1) || F < 1 || F > 64 || nf < 1 || nf > 4096) {
        fprintf(stderr, "bad weights header\n"); return 3;
    }
    long hl = d / 2;
    if (nw != 16 + 8L * (2L * d + 2L * F * hl + 3L * nf + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *W8 = (const double *)(hd + 4);
    const double *mu = W8, *sd = mu + d;
    const double *cs = sd + d, *sn = cs + F * hl;
    const double *fmu = sn + F * hl, *fsd = fmu + nf, *W = fsd + nf;
    double bias = W[nf], tau = W[nf + 1];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *z = malloc(sizeof(double) * d);
    double *m1 = malloc(sizeof(double) * F), *m2 = malloc(sizeof(double) * F);
    double *f = malloc(sizeof(double) * nf);
    unsigned char cls[1];

    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) {
            double v = (xi[j] / 255.0) * 8.0 - 4.0;
            z[j] = (v - mu[j]) / sd[j];
        }
        double maxz = 0.0, sumaz = 0.0, nz4 = 0.0, s1 = 0.0, s2 = 0.0;
        for (int j = 0; j < d; j++) {
            double a = fabs(z[j]);
            if (a > maxz) maxz = a;
            sumaz += a;
            if (z[j] > 4.0) nz4 += 1.0;
            s1 += z[j]; s2 += z[j] * z[j];
        }
        double mz = s1 / d;
        f[3] = sqrt(s2 / d - mz * mz);
        double dmax = 0.0, dsum = 0.0, ddmax = 0.0;
        for (int j = 1; j < d; j++) {
            double a = fabs(z[j] - z[j - 1]);
            if (a > dmax) dmax = a;
            dsum += a;
        }
        for (int j = 2; j < d; j++) {
            double a = fabs((z[j] - z[j - 1]) - (z[j - 1] - z[j - 2]));
            if (a > ddmax) ddmax = a;
        }
        double sh16 = 0.0;
        for (int j = d - 16; j < d; j++) sh16 += z[j];
        for (int j = 0; j < 16; j++) sh16 -= z[j];
        double run = z[0] + z[1] + z[2] + z[3] + z[4] + z[5] + z[6] + z[7];
        double movmax = fabs(run / 8.0);
        for (int j = 8; j < d; j++) {
            run += z[j] - z[j - 8];
            double a = fabs(run / 8.0);
            if (a > movmax) movmax = a;
        }
        double hh = 0.0;
        for (int j = hl; j < d; j++) hh += z[j];
        for (int j = 0; j < hl; j++) hh -= z[j];

        f[0] = maxz; f[1] = sumaz / d; f[2] = nz4;
        f[4] = dmax; f[5] = fabs(sh16 / 16.0); f[6] = movmax;
        f[7] = fabs(hh / hl); f[8] = dsum / (d - 1); f[9] = ddmax;
        double sm1 = 0.0, sm2 = 0.0, lrmax = 0.0;
        for (int q = 0; q < F; q++) {
            double a = 0.0, b = 0.0;
            for (int t = 0; t < hl; t++) { a += z[t] * cs[q * hl + t]; b += z[t] * sn[q * hl + t]; }
            m1[q] = sqrt(a * a + b * b); sm1 += m1[q];
            a = 0.0; b = 0.0;
            for (int t = 0; t < hl; t++) { a += z[hl + t] * cs[q * hl + t]; b += z[hl + t] * sn[q * hl + t]; }
            m2[q] = sqrt(a * a + b * b); sm2 += m2[q];
            double lr = fabs(log((m2[q] + 1e-9) / (m1[q] + 1e-9)));
            if (lr > lrmax) lrmax = lr;
        }
        f[10 + q_dummy(0)] = 0.0; /* unreachable; keeps compilers honest about q scope */
        for (int q = 0; q < F; q++) f[10 + q] = m1[q];
        for (int q = 0; q < F; q++) f[10 + F + q] = m2[q];
        f[10 + 2 * F] = lrmax;
        f[11 + 2 * F] = log(sm2 + 1e-9) - log(sm1 + 1e-9);

        double s = bias;
        for (int j = 0; j < nf; j++) s += W[j] * ((f[j] - fmu[j]) / fsd[j]);
        cls[0] = s > tau ? 1 : 0;
        put_rec(stdout, cls, 1);
    }
    return 0;
}
```