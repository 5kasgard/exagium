```hypothesis
Family "anostat-log": a hand-crafted statistical/spectral feature extractor (17 features per 64-sample window:
mean, std, min, max, max/mean |x-mean|, max/mean |first difference|, half-mean gap, diff-energy ratio,
Goertzel amplitudes at 1..6 cycles per window, index and amplitude of the dominant frequency, and residual
std/max after removing the dominant sinusoid) followed by standardized multinomial logistic regression.
Spike anomalies show up in max|x-mean| and max|diff|; level shifts in the half-mean gap; frequency changes in
the off-dominant Goertzel amplitudes and residual energy. Unlike conv/cnn attempts, features are computed
exactly in both numpy and C, so there is no shape/broadcast fragility, and inference is a few hundred flops
per item. Failure mode: if the dev accuracy stays near the 0.905 majority floor or below label-linear's
regime (< ~0.97) while spec-style features reach 0.981, the feature set is missing the anomaly signature.
Expected: ~0.98 dev accuracy at a few hundred instructions per item, i.e. on the accuracy-cost front.
```
```python
"""anostat-log: statistical/spectral features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (x = byte*8/255 - 4): mean, std, min, max, max|x-mean|, max|d1|, mean|d1|,
half-mean gap, var(d1)/var(x), Goertzel amps k=1..6, best-k index, best amp, residual std and max
after removing the dominant sinusoid. Standardized; Adam full-batch logistic, fixed iterations.
weights.bin: int32 magic 0x31464E41, nf, C; float32 mu[nf], sd[nf], W[nf*C], b[C]."""
import json, struct, sys

import numpy as np

SEED, ITERS, LR, L2 = 1, 4000, 0.05, 1e-4
NF = 17
TWOPI = 2.0 * np.pi


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(B):
    X = (B.astype(np.float64) * (8.0 / 255.0)) - 4.0
    n, d = X.shape
    m = X.mean(1)
    sd = X.std(1)
    dev = np.abs(X - m[:, None])
    d1 = np.diff(X, axis=1)
    ad1 = np.abs(d1)
    gap = X[:, :d // 2].mean(1) - X[:, d // 2:].mean(1)
    ratio = d1.var(1) / (X.var(1) + 1e-9)
    t = TWOPI * np.arange(d) / d
    amps = np.empty((n, 6))
    for k in range(1, 7):
        c, s = np.cos(k * t), np.sin(k * t)
        amps[:, k - 1] = np.sqrt((X @ c) ** 2 + (X @ s) ** 2) / (d / 2.0)
    best = amps.argmax(1)
    bamp = amps[np.arange(n), best]
    resid = np.empty_like(X)
    for i in range(n):
        k = best[i] + 1
        c, s = np.cos(k * t), np.sin(k * t)
        xc, xs = (X[i] @ c) / (d / 2.0), (X[i] @ s) / (d / 2.0)
        resid[i] = X[i] - (xc * c + xs * s)
    rsd = resid.std(1)
    rmax = np.abs(resid).max(1)
    F = np.column_stack([m, sd, X.min(1), X.max(1), dev.max(1), ad1.max(1),
                         ad1.mean(1), gap, ratio, amps, best / 5.0, bamp, rsd, rmax])
    return F


def main():
    card = json.load(open(sys.argv[1]))
    B = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(B)
    mu, sg = F.mean(0), F.std(0)
    sg[sg < 1e-9] = 1.0
    Z = (F - mu) / sg
    n, nf = Z.shape
    Y = np.zeros((n, C))
    Y[np.arange(n), y] = 1.0
    rng = np.random.default_rng(SEED)
    W = np.zeros((nf, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, ITERS + 1):
        S = Z @ W + b
        S -= S.max(1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(1, keepdims=True)
        G = (P - Y) / n
        gW = Z.T @ G + L2 * W
        gb = G.sum(0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x31464E41, nf, C)
    out += mu.astype("<f4").tobytes() + sg.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anostat-log inference: ./infer weights.bin in.rec N
 * Recomputes the 17 statistical/spectral features in C and applies the exported logistic model.
 * weights.bin: int32 magic 0x31464E41, nf, C; float32 mu[nf], sd[nf], W[nf*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 17
#define D 64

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

static double ct[D], st[D]; /* cos(k t), sin(k t) for k = 1..6, precomputed once */

static void trig_init(void) {
    for (int k = 1; k <= 6; k++)
        for (int i = 0; i < D; i++) {
            double t = 2.0 * M_PI * (double)k * (double)i / (double)D;
            ct[(k - 1) * D + i] = cos(t);
            st[(k - 1) * D + i] = sin(t);
        }
}

static void features(const unsigned char *b, double *F) {
    double x[D], m = 0, sd = 0, mn, mx, devmax = 0, d1max = 0, d1abs = 0, gap, ratio, varx = 0;
    for (int i = 0; i < D; i++) { x[i] = (double)b[i] * (8.0 / 255.0) - 4.0; m += x[i]; }
    m /= D;
    for (int i = 0; i < D; i++) {
        double e = x[i] - m; varx += e * e;
        if (i) { double dd = x[i] - x[i - 1], a = fabs(dd); if (a > d1max) d1max = a; d1abs += a; }
    }
    sd = sqrt(varx / D);
    mn = mx = x[0];
    for (int i = 0; i < D; i++) {
        if (x[i] < mn) mn = x[i];
        if (x[i] > mx) mx = x[i];
        double a = fabs(x[i] - m); if (a > devmax) devmax = a;
    }
    d1abs /= (D - 1);
    double h1 = 0, h2 = 0;
    for (int i = 0; i < D / 2; i++) { h1 += x[i]; h2 += x[i + D / 2]; }
    gap = h1 / (D / 2) - h2 / (D / 2);
    double vard = 0, md1 = 0;
    for (int i = 1; i < D; i++) { double e = x[i] - x[i - 1]; vard += e * e; md1 += e; }
    md1 /= (D - 1);
    for (int i = 1; i < D; i++) { double e = x[i] - x[i - 1] - md1; vard += -e * md1; }
    vard = 0;
    for (int i = 1; i < D; i++) { double e = x[i] - x[i - 1]; vard += (e - md1) * (e - md1); }
    vard /= (D - 1);
    ratio = vard / (varx / D + 1e-9);
    double amps[6]; int best = 0;
    for (int k = 0; k < 6; k++) {
        double sc = 0, ss = 0;
        for (int i = 0; i < D; i++) { sc += x[i] * ct[k * D + i]; ss += x[i] * st[k * D + i]; }
        amps[k] = sqrt(sc * sc + ss * ss) / (D / 2.0);
        if (amps[k] > amps[best]) best = k;
    }
    int k = best + 1;
    double sc = 0, ss = 0, rs[64], rsd = 0, rm = 0, rmean = 0;
    for (int i = 0; i < D; i++) { sc += x[i] * ct[(k - 1) * D + i]; ss += x[i] * st[(k - 1) * D + i]; }
    sc /= (D / 2.0); ss /= (D / 2.0);
    for (int i = 0; i < D; i++) {
        rs[i] = x[i] - (sc * ct[(k - 1) * D + i] + ss * st[(k - 1) * D + i]);
        rmean += rs[i];
    }
    rmean /= D;
    for (int i = 0; i < D; i++) {
        double e = rs[i] - rmean; rsd += e * e;
        double a = fabs(rs[i] - rmean); if (a > rm) rm = a;
    }
    rsd = sqrt(rsd / D);
    F[0] = m; F[1] = sd; F[2] = mn; F[3] = mx; F[4] = devmax; F[5] = d1max; F[6] = d1abs;
    F[7] = gap; F[8] = ratio;
    for (int j = 0; j < 6; j++) F[9 + j] = amps[j];
    F[15] = best / 5.0; F[16] = amps[best]; F[17] = rsd; F[18] = rm;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], C = hd[2];
    if (nf != NF || C < 2 || C > 256 ||
        nw != 12L + 4L * (2L * nf + (long)nf * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sg = mu + nf, *W = sg + nf, *b = W + (long)nf * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double F[NF];
    trig_init();
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != D) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, D); return 3; }
        features(xi, F);
        double s[256];
        for (int c = 0; c < C; c++) {
            double z = b[c];
            for (int j = 0; j < NF; j++) {
                double zz = (F[j] - (double)mu[j]) / ((double)sg[j] < 1e-9 ? 1.0 : (double)sg[j]);
                z += zz * (double)W[(long)j * C + c];
            }
            s[c] = z;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```