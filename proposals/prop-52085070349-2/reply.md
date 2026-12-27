```hypothesis
Family: label-specfit — physics-matched features + logistic head for anomaly windows.
The three anomaly types (point spike, level shift, frequency change) are exactly captured by
cheap signal statistics: max standardized deviation and line-detrend residual (spike/shift),
second-half minus first-half mean (level shift), and a 64-point DFT log-power spectrum with
peak-ratio / high-band / spectral-entropy features (frequency change). A linear model on these
~44 features should beat label-linear, which must learn the same detectors from raw byte tables
with 10% positives and only 4000 examples. Training is deterministic full-batch Adam logistic
regression (class-balanced), seconds of runtime; inference is O(64*32) flops per item — likely
cheaper per item than the 64*256*2 table lookups of label-linear too.
Failure mode: if anomalies are not linearly separable in these features (e.g. subtle frequency
changes inside the noise floor), dev accuracy will sit at or below the ~0.90 majority floor,
which would show the family does not work.
```

```python
"""label-specfit: signal features (max deviation, line-detrended residual, half-means, first
differences, 64-point DFT log-power spectrum + peak/high-band/entropy) + balanced logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, stdlib+numpy)
weights.bin: int32 magic 0x31414546, nf, C; float64 mu[nf], invsd[nf], W[nf*C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED = 1
ITERS, LR, WD = 4000, 0.05, 1e-3
MAGIC = 0x31414546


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
    tb = t.mean()
    tv = ((t - tb) ** 2).sum()
    xm = X.mean(1)
    sd = np.maximum(X.std(1), 1e-9)
    maxdev = np.abs(X - xm[:, None]).max(1) / sd
    sl = ((X - xm[:, None]) * (t - tb)).sum(1) / tv
    r = X - xm[:, None] - sl[:, None] * t
    rsd = np.maximum(r.std(1), 1e-9)
    rmax = np.abs(r).max(1) / rsd
    half = d // 2
    shift = (X[:, half:].mean(1) - X[:, :half].mean(1)) / sd
    dd = np.diff(X, axis=1)
    dmean = dd.mean(1)
    dstd = dd.std(1)
    dmax = np.abs(dd).max(1)
    ang = 2.0 * np.pi * np.outer(np.arange(1, half + 1), t) / d
    Xc = X - xm[:, None]
    Re = Xc @ np.cos(ang).T
    Im = -(Xc @ np.sin(ang).T)
    e = Re * Re + Im * Im
    tot = e.sum(1) + 1e-30
    le = np.log(e + 1e-30)
    pk = e.max(1) / tot
    hi = e[:, 8:].sum(1) / tot
    p = e / tot[:, None]
    ent = -(p * np.log(p + 1e-300)).sum(1)
    return np.column_stack([xm, sd, maxdev, shift, rsd, rmax, dmean, dstd, dmax,
                            le, pk, hi, ent])


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    X = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = X.shape[0]
    F = features(X)
    nf = F.shape[1]
    mu = F.mean(0)
    sg = np.maximum(F.std(0), 1e-9)
    Z = (F - mu) / sg
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    cw = n / (C * np.maximum(cnt, 1.0))
    sw = cw[y]
    sw = sw / sw.sum()
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    ZT = Z.T
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S = S - S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) * sw[:, None]
        gW = ZT @ G + WD * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, nf, C)
    out += mu.astype("<f8").tobytes() + (1.0 / sg).astype("<f8").tobytes()
    out += W.reshape(-1).astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-specfit: ./infer weights.bin in.rec N
 * Recomputes the same signal features as train.py per 64-byte record and applies a linear
 * classifier. Weights: int32 magic 0x31414546, nf, C; float64 mu[nf], invsd[nf], W[nf*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAGIC 0x31414546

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

static double g_cos[MAXD / 2][MAXD], g_sin[MAXD / 2][MAXD];

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nf, C;
    memcpy(&magic, wb, 4); memcpy(&nf, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != MAGIC || nf < 1 || C < 1 || C > 256 ||
        nw != 12 + 8L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 12);
    const double *invsd = mu + nf;
    const double *W = invsd + nf;
    const double *B = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    int d = MAXD, half = d / 2;
    for (int k = 0; k < half; k++)
        for (int j = 0; j < d; j++) {
            g_cos[k][j] = cos(2.0 * M_PI * (k + 1) * j / (double)d);
            g_sin[k][j] = sin(2.0 * M_PI * (k + 1) * j / (double)d);
        }
    double t[MAXD], tb = 0.0, tv = 0.0;
    for (int j = 0; j < d; j++) { t[j] = j; tb += t[j]; }
    tb /= d;
    for (int j = 0; j < d; j++) tv += (t[j] - tb) * (t[j] - tb);
    double F[13 + MAXD / 2], sc[256];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double xd[MAXD], xm = 0.0;
        for (int j = 0; j < d; j++) { xd[j] = xi[j] * (8.0 / 255.0) - 4.0; xm += xd[j]; }
        xm /= d;
        double v = 0.0, mv = 0.0;
        for (int j = 0; j < d; j++) {
            double z = xd[j] - xm; v += z * z;
            if (fabs(z) > mv) mv = fabs(z);
        }
        double sd = sqrt(v / d); if (sd < 1e-9) sd = 1e-9;
        double maxdev = mv / sd;
        double sl = 0.0;
        for (int j = 0; j < d; j++) sl += (t[j] - tb) * (xd[j] - xm);
        sl /= tv;
        double rs = 0.0, rm = 0.0;
        for (int j = 0; j < d; j++) {
            double r = xd[j] - xm - sl * t[j];
            rs += r * r;
            if (fabs(r) > rm) rm = fabs(r);
        }
        rs = sqrt(rs / d); if (rs < 1e-9) rs = 1e-9;
        double rmax = rm / rs;
        double m1 = 0.0, m2 = 0.0;
        for (int j = 0; j < half; j++) { m1 += xd[j]; m2 += xd[half + j]; }
        double shift = (m2 - m1) / half / sd;
        double dm = 0.0;
        double dd[MAXD - 1];
        for (int j = 0; j < d - 1; j++) { dd[j] = xd[j + 1] - xd[j]; dm += dd[j]; }
        dm /= (d - 1);
        double dv = 0.0, dmx = 0.0;
        for (int j = 0; j < d - 1; j++) {
            dv += (dd[j] - dm) * (dd[j] - dm);
            if (fabs(dd[j]) > dmx) dmx = fabs(dd[j]);
        }
        double dstd = sqrt(dv / (d - 1));
        double Re[MAXD / 2], Im[MAXD / 2], e[MAXD / 2], tot = 1e-30, emax = 0.0, hi = 0.0;
        for (int q = 0; q < half; q++) { Re[q] = 0.0; Im[q] = 0.0; }
        for (int j = 0; j < d; j++) {
            double z = xd[j] - xm;
            for (int q = 0; q < half; q++) {
                Re[q] += z * g_cos[q][j];
                Im[q] -= z * g_sin[q][j];
            }
        }
        for (int q = 0; q < half; q++) {
            e[q] = Re[q] * Re[q] + Im[q] * Im[q];
            tot += e[q];
            if (e[q] > emax) emax = e[q];
            if (q >= 8) hi += e[q];
        }
        double pk = emax / tot, hr = hi / tot, ent = 0.0;
        for (int q = 0; q < half; q++) {
            double p = e[q] / tot;
            ent -= p * log(p + 1e-300);
        }
        int f = 0;
        F[f++] = xm; F[f++] = sd; F[f++] = maxdev; F[f++] = shift;
        F[f++] = rs; F[f++] = rmax; F[f++] = dm; F[f++] = dstd; F[f++] = dmx;
        for (int q = 0; q < half; q++) F[f++] = log(e[q] + 1e-30);
        F[f++] = pk; F[f++] = hr; F[f++] = ent;
        if (f != nf) { fprintf(stderr, "feature count mismatch\n"); return 3; }
        for (int c = 0; c < C; c++) {
            double s = B[c];
            for (int q = 0; q < nf; q++)
                s += W[(long)c * nf + q] * ((F[q] - mu[q]) * invsd[q]);
            sc[c] = s;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```