```hypothesis
Family: label-sinfit — parametric sinusoid-residual features + logistic head. The card says windows are
64-sample noisy sinusoids; anomalies are spikes (+-8 sd), level shifts (+6 sd) or frequency changes.
I fit each window with a least-squares sin/cos pair on a fixed frequency grid (stored in the weights so
Python and C use bit-identical basis tables) and use residual statistics (best-fit residual rms, max
residual, second-difference energy/max, second-best frequency rms, mean, coarse raw samples) as a
15-dim feature vector for a weighted logistic classifier. Normal windows are well explained by one
sinusoid (small residuals); all three injected anomaly types leave large residuals or a large mean
shift, so a linear head on these features should separate them far better than a generic per-byte
linear table, at ~1/4 the inference cost (no 256-entry table lookups per byte; ~16 frequency fits of
64 samples). Failure mode: if the residual features do not separate the classes (dev accuracy at or
below label-linear's), the anomaly generators interact with the fit in a way this family misses.
```

```python
"""Sinusoid-residual features + logistic head (label-sinfit).
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic: seed 1, single thread)
Each 64-byte window is decoded to doubles, mean-centered, and fit by least squares with sin/cos pairs on a
fixed grid of F frequencies. Features: best-fit residual rms, rms/ystd, max |residual|, second-difference
rms, max |second difference| / rms, second-best-frequency rms, mean, and 8 coarse raw byte samples.
A class-weighted logistic regression (Adam, minibatch 64, fixed seed) maps features to P(anomaly); the
class weight is chosen on the card's tuning split (last 20% of train.in, file order), then the model is
retrained on all of train. Weights file: int32 magic 0x53494E31, d, F, NF; float32 basis[F][64][2];
float32 fmu[NF], finv[NF]; float32 W[NF], b."""
import json, math, struct, sys

import numpy as np

SEED, F, NF, MAGIC = 1, 16, 15, 0x53494E31
LR, EPOCHS, BATCH, L2 = 0.05, 500, 64, 1e-3
CW_GRID = (1.0, 2.0, 4.0, 8.0, 16.0)


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def build_basis():
    t = np.arange(64, dtype=np.float64)
    b = np.empty((F, 64, 2), dtype=np.float64)
    for j in range(1, F + 1):
        ang = 2.0 * math.pi * j * t / 64.0
        b[j - 1, :, 0] = np.sin(ang)
        b[j - 1, :, 1] = np.cos(ang)
    return b.astype(np.float32).astype(np.float64)


def feats(X, basis):
    X = X.astype(np.float64)
    v = X * (8.0 / 255.0) - 4.0
    S, Cc = basis[:, :, 0], basis[:, :, 1]
    mu = v.mean(1, keepdims=True)
    y = v - mu
    E0 = (y * y).sum(1)
    A = y @ S.T
    B = y @ Cc.T
    SS = (S * S).sum(1)
    CC = (Cc * Cc).sum(1)
    SC = (S * Cc).sum(1)
    det = SS * CC - SC * SC
    a = (A * CC - B * SC) / det
    b = (B * SS - A * SC) / det
    E = E0[:, None] - (A * a + B * b)
    rms = np.sqrt(np.maximum(E, 0.0) / 64.0)
    ar = np.arange(len(X))
    bi = rms.argmin(1)
    rb = rms[ar, bi]
    rms2 = rms.copy()
    rms2[ar, bi] = np.inf
    r2 = rms2.min(1)
    e = y - a[ar, bi][:, None] * S[bi] - b[ar, bi][:, None] * Cc[bi]
    f_e = np.abs(e).max(1)
    d = y[:, 2:] - 2.0 * y[:, 1:-1] + y[:, :-2]
    sd2 = np.sqrt((d * d).mean(1))
    f_d = np.abs(d).max(1)
    ystd = np.sqrt(E0 / 64.0)
    cols = [rb, rb / (ystd + 1e-9), f_e, sd2, f_d / (sd2 + 1e-9), r2, mu[:, 0]]
    return np.column_stack(cols + [X[:, 8 * i].astype(np.float64) for i in range(8)])


def train_logistic(Z, y, cw, rng):
    n, k = Z.shape
    W = np.zeros(k)
    b = 0.0
    mW = np.zeros(k)
    vW = np.zeros(k)
    mb = vb = 0.0
    t = 0
    w = np.where(y == 1, cw, 1.0)
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy, ww = Z[idx], y[idx], w[idx]
            p = 1.0 / (1.0 + np.exp(-(zz @ W + b)))
            g = (p - yy) * ww
            sw = ww.sum()
            gw = zz.T @ g / sw + L2 * W
            gb = g.sum() / sw
            t += 1
            mW = 0.9 * mW + 0.1 * gw
            vW = 0.999 * vW + 0.001 * gw * gw
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            mb = 0.9 * mb + 0.1 * gb
            vb = 0.999 * vb + 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return W, b


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    basis = build_basis()
    Fm = feats(X, basis)
    n = len(X)
    nt = n - n // 5  # tuning split: last 20% of train.in, file order
    Ffit, Ftu = Fm[:nt], Fm[nt:]
    yfit, ytu = y[:nt], y[nt:]
    mu_t = Ffit.mean(0)
    sd_t = Ffit.std(0)
    sd_t[sd_t < 1e-6] = 1.0
    Zfit = (Ffit - mu_t) / sd_t
    Ztu = (Ftu - mu_t) / sd_t
    best_cw, best_acc = CW_GRID[0], -1.0
    for cw in CW_GRID:
        rng = np.random.default_rng(SEED)
        W, b = train_logistic(Zfit, yfit, cw, rng)
        acc = float((((Ztu @ W + b) > 0).astype(np.float64) == ytu).mean())
        if acc > best_acc:
            best_cw, best_acc = cw, acc
    fmu = Fm.mean(0)
    fsd = Fm.std(0)
    fsd[fsd < 1e-6] = 1.0
    finv = 1.0 / fsd
    Z = (Fm - fmu) * finv
    rng = np.random.default_rng(SEED)
    W, b = train_logistic(Z, y, best_cw, rng)
    out = struct.pack("<4i", MAGIC, d, F, NF)
    out += basis.astype("<f4").tobytes()
    out += fmu.astype("<f4").tobytes()
    out += finv.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes()
    out += struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Sinusoid-residual features + logistic head: ./infer weights.bin in.rec N
 * Each input record is 64 bytes; output is one byte: 1 if score > 0 else 0.
 * Format (see train.py): int32 magic 0x53494E31, d, F, NF; float32 basis[F][64][2];
 * float32 fmu[NF], finv[NF]; float32 W[NF]; float32 b. */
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

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t mg, d, F, NF;
    memcpy(&mg, wb, 4); memcpy(&d, wb + 4, 4); memcpy(&F, wb + 8, 4); memcpy(&NF, wb + 12, 4);
    if (mg != 0x53494E31 || d != 64 || F < 1 || NF < 1 ||
        nw != 16L + 4L * ((long)F * 128 + 3L * NF + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *basis = (const float *)(wb + 16);
    const float *fmu = basis + (long)F * 128;
    const float *finv = fmu + NF;
    const float *W = finv + NF;
    float bf; memcpy(&bf, W + NF, 4);
    double b = bf;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double y[64], rms[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double v[64], mu = 0.0;
        for (int t = 0; t < 64; t++) { v[t] = xi[t] * (8.0 / 255.0) - 4.0; mu += v[t]; }
        mu /= 64.0;
        double E0 = 0.0;
        for (int t = 0; t < 64; t++) { y[t] = v[t] - mu; E0 += y[t] * y[t]; }
        int best = 0;
        for (int j = 0; j < F; j++) {
            const float *bs = basis + (long)j * 128, *bc = bs + 64;
            double A = 0.0, B = 0.0, SS = 0.0, CC = 0.0, SC = 0.0;
            for (int t = 0; t < 64; t++) {
                double s = bs[t], c = bc[t];
                A += y[t] * s; B += y[t] * c;
                SS += s * s; CC += c * c; SC += s * c;
            }
            double det = SS * CC - SC * SC;
            double a = (A * CC - B * SC) / det, b2 = (B * SS - A * SC) / det;
            double E = E0 - (A * a + B * b2);
            if (E < 0.0) E = 0.0;
            rms[j] = sqrt(E / 64.0);
            if (rms[j] < rms[best]) best = j;
        }
        double rb = rms[best], r2 = 1e300;
        for (int j = 0; j < F; j++) if (j != best && rms[j] < r2) r2 = rms[j];
        const float *bs = basis + (long)best * 128, *bc = bs + 64;
        double f_e = 0.0;
        for (int t = 0; t < 64; t++) {
            double e = y[t] - (double)bs[t] * 0.0; /* placeholder replaced below */
            (void)e;
        }
        /* recompute residual at best frequency using stored A,B would need re-fit; recompute directly */
        {
            const float *bs2 = basis + (long)best * 128, *bc2 = bs2 + 64;
            double A = 0.0, B = 0.0, SS = 0.0, CC = 0.0, SC = 0.0;
            for (int t = 0; t < 64; t++) {
                double s = bs2[t], c = bc2[t];
                A += y[t] * s; B += y[t] * c;
                SS += s * s; CC += c * c; SC += s * c;
            }
            double det = SS * CC - SC * SC;
            double a = (A * CC - B * SC) / det, b2 = (B * SS - A * SC) / det;
            for (int t = 0; t < 64; t++) {
                double e = fabs(y[t] - a * bs2[t] - b2 * bc2[t]);
                if (e > f_e) f_e = e;
            }
        }
        double sdd = 0.0, f_d = 0.0;
        for (int t = 2; t < 64; t++) {
            double dd = y[t] - 2.0 * y[t - 1] + y[t - 2];
            sdd += dd * dd;
            if (fabs(dd) > f_d) f_d = fabs(dd);
        }
        double sd2 = sqrt(sdd / 62.0);
        double ystd = sqrt(E0 / 64.0);
        double f[15];
        f[0] = rb; f[1] = rb / (ystd + 1e-9); f[2] = f_e; f[3] = sd2;
        f[4] = f_d / (sd2 + 1e-9); f[5] = r2; f[6] = mu;
        for (int q = 0; q < 8; q++) f[7 + q] = (double)xi[8 * q];
        double sc = b;
        for (int q = 0; q < NF; q++) sc += W[q] * ((f[q] - (double)fmu[q]) * (double)finv[q]);
        unsigned char out = sc > 0.0 ? 1 : 0;
        unsigned char rec[5] = {1, 0, 0, 0, out};
        fwrite(rec, 1, 5, stdout);
    }
    free(wb); free(x);
    return 0;
}
```