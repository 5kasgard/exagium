```hypothesis
Family: label-harmres — "harmonic residual" feature logistic regression. Each 64-sample window is
modelled as one dominant sinusoid: we take DFT magnitudes at k=1..6, remove the best-fitting
harmonic, and use the residual statistics (mean, std, max, diff-std), the runner-up/peak magnitude
ratio, and the max raw first difference as a 12-d feature vector for a single logistic unit.
Why it fits: normal windows are clean noisy sinusoids, so they concentrate energy in one low
harmonic and leave a small, zero-mean residual; all three injected anomaly types break exactly
this structure (spike -> max residual/diff, level shift -> residual mean, frequency change ->
residual std and magnitude ratio). It is a different family from the table/LUT ones, and inference
is ~384 mults + one dot product per item, far cheaper than any table model.
Falsification: if dev accuracy is at or below the label-linear baseline, the hand-crafted residual
features do not capture the anomaly modes and the family should be dropped.
```

```python
"""label-harmres: harmonic-residual feature logistic regression for 64-sample sinusoid windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, numpy only)
Each window is fit with cos/sin harmonics k=1..6; features are the six DFT magnitudes, the
second/peak magnitude ratio, residual (after removing the peak harmonic) mean/std/max, residual
diff-std, and max |first difference| of the raw signal. A single logistic unit is trained on
standardized features with full-batch Adam. Weights file: int32 magic 0x4E414C31, int32 d,
int32 F, then float32 mu[F], sd[F], w[F], b."""
import json, struct, sys

import numpy as np

L = 64
SEED, STEPS, LR, L2 = 1, 6000, 0.05, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Y):
    n = Y.shape[0]
    i = np.arange(L)
    mags = np.zeros((n, 6))
    coef = np.zeros((n, 6, 2))
    for k in range(1, 7):
        c = np.cos(2 * np.pi * k * i / L)
        s = np.sin(2 * np.pi * k * i / L)
        a = (Y @ c) * (2.0 / L)
        b = (Y @ s) * (2.0 / L)
        mags[:, k - 1] = np.hypot(a, b)
        coef[:, k - 1, 0] = a
        coef[:, k - 1, 1] = b
    kb = np.argmax(mags, axis=1)
    rows = np.arange(n)
    a, b = coef[rows, kb, 0], coef[rows, kb, 1]
    kbest = kb + 1
    r = Y - a[:, None] * np.cos(2 * np.pi * kbest[:, None] * i[None, :] / L) \
          - b[:, None] * np.sin(2 * np.pi * kbest[:, None] * i[None, :] / L)
    sm = np.sort(mags, axis=1)
    ratio = sm[:, -2] / np.maximum(sm[:, -1], 1e-12)
    rmean = r.mean(axis=1)
    rstd = r.std(axis=1)
    rmax = np.abs(r).max(axis=1)
    dstd = np.diff(r, axis=1).std(axis=1)
    gdiffmax = np.abs(np.diff(Y, axis=1)).max(axis=1)
    return np.column_stack([mags, ratio, rstd, rmean, rmax, dstd, gdiffmax]).astype(np.float64)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    Y = X * (8.0 / 255.0) - 4.0
    F = feats(Y)
    n, nf = F.shape
    mu = F.mean(axis=0)
    sd = F.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (F - mu) / sd
    rng = np.random.default_rng(SEED)
    w = np.zeros(nf)
    b = 0.0
    mw = np.zeros(nf); vw = np.zeros(nf)
    mb = 0.0; vb = 0.0
    for t in range(1, STEPS + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        g = p - y
        gw = (Z.T @ g) / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", 0x4E414C31, d, nf)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-harmres: ./infer weights.bin in.rec N
 * Features (see train.py): DFT magnitudes k=1..6, magnitude ratio, residual stats after removing
 * the peak harmonic, residual diff-std, max |first difference|. One logistic unit, threshold 0.
 * Weights file: int32 magic 0x4E414C31, int32 d, int32 F, float32 mu[F], sd[F], w[F], b.
 * Output: one byte per record, the predicted class (0 or 1). */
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

#define KMAX 6

static float CS[KMAX][64], SN[KMAX][64];

static void init_trig(void) {
    for (int k = 1; k <= KMAX; k++)
        for (int i = 0; i < 64; i++) {
            double a = 2.0 * M_PI * k * i / 64.0;
            CS[k - 1][i] = (float)cos(a);
            SN[k - 1][i] = (float)sin(a);
        }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    init_trig();
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    int32_t mg, d, F;
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4);
    if (mg != 0x4E414C31 || d < 1 || d > 65536 || F < 1 || F > 4096 ||
        nw != 12L + 12L * F + 4L) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(wb + 12), *sd = mu + F, *w = sd + F;
    float bias;
    memcpy(&bias, wb + 12 + 12L * F, 4);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        if (d < 2) { fprintf(stderr, "need d >= 2\n"); return 3; }
        double y[65536];
        for (int j = 0; j < d; j++) y[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double mags[KMAX], ca[KMAX], sa[KMAX];
        int kbest = 0;
        double b1 = -1.0, b2 = -1.0;
        for (int kk = 0; kk < KMAX; kk++) {
            double a = 0.0, b = 0.0;
            for (int j = 0; j < d; j++) {
                a += y[j] * CS[kk][j % 64];
                b += y[j] * SN[kk][j % 64];
            }
            a *= 2.0 / d; b *= 2.0 / d;
            ca[kk] = a; sa[kk] = b;
            mags[kk] = sqrt(a * a + b * b);
            if (mags[kk] > b1) { b2 = b1; b1 = mags[kk]; kbest = kk; }
            else if (mags[kk] > b2) { b2 = mags[kk]; }
        }
        double r[65536], rsum = 0.0, rmean, rstd = 0.0, rmax = 0.0, dsum = 0.0, dsq = 0.0, gmax = 0.0;
        for (int j = 0; j < d; j++)
            r[j] = y[j] - ca[kbest] * CS[kbest][j % 64] - sa[kbest] * SN[kbest][j % 64];
        for (int j = 0; j < d; j++) rsum += r[j];
        rmean = rsum / d;
        for (int j = 0; j < d; j++) {
            double e = r[j] - rmean;
            rstd += e * e;
            if (fabs(r[j]) > rmax) rmax = fabs(r[j]);
        }
        rstd = sqrt(rstd / d);
        for (int j = 1; j < d; j++) {
            double e = r[j] - r[j - 1];
            dsum += e; dsq += e * e;
        }
        double dstd = sqrt(dsq / (d - 1) - (dsum / (d - 1)) * (dsum / (d - 1)));
        for (int j = 1; j < d; j++) {
            double e = fabs(y[j] - y[j - 1]);
            if (e > gmax) gmax = e;
        }
        double f[6 + 6];
        for (int kk = 0; kk < KMAX; kk++) f[kk] = mags[kk];
        f[6] = b2 / (b1 > 1e-12 ? b1 : 1e-12);
        f[7] = rstd; f[8] = rmean; f[9] = rmax; f[10] = dstd; f[11] = gmax;
        double z = bias;
        for (int j = 0; j < F && j < 12; j++) z += w[j] * ((f[j] - mu[j]) / sd[j]);
        unsigned char out = z > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```