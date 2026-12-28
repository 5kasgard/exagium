```hypothesis
Family: label-sigfeat — signal-statistic features + per-byte z-scored values fed to a multinomial logistic model.
The three injected anomaly types are each directly exposed by cheap statistics: spikes by max |y_i - (y_{i-1}+y_{i+1})/2|
and max |second difference|; level shifts by half-window mean gap and max gap of adjacent 8-sample means; frequency
changes by the mean/std of first differences relative to amplitude. A linear model on raw quantized bytes must learn
these shift-invariant detectors from scratch; giving them as features should reach higher dev accuracy at similar or
lower per-item cost (one pass, ~64 table adds + 10 features). Features are computed with identical sequential double
arithmetic in Python and C (with -ffp-contract=off), so train/infer agree bit-for-bit.
Failure mode: if dev accuracy does not beat the label-linear table baseline (or its own ablation without features),
the hand-crafted statistics do not capture the generators and the family should be dropped.
```

```python
"""Signal-feature family for fixed-size byte label tasks (task: anomaly).
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window (double, sequential loops identical to infer.c): y_i = b_i*8/255 - 4;
max|first diff|, mean|first diff|, std(first diff), max|second diff|, max|y_i - mid(y_{i-1},y_{i+1})|,
|mean(second half) - mean(first half)|, max gap of adjacent 8-sample mean windows, max |y_i - movavg5|,
range, std(y). Inputs to a softmax logistic model: per-byte z-scored values + standardized features.
Weights format: int32 magic 0x31464753, d, F, C; then little-endian float64:
T[d][256][C] (per-byte table, pre-scaled), b[C], Wf[F][C], fmu[F], fsd[F]."""
import json, math, struct, sys

import numpy as np

MAGIC = 0x31464753
SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
W = 8  # rolling window for the shift feature


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(b):
    d = len(b)
    y = [b[i] * (8.0 / 255.0) - 4.0 for i in range(d)]
    dmax = 0.0
    dsum = 0.0
    for i in range(1, d):
        dv = y[i] - y[i - 1]
        dsum += dv
        a = dv if dv >= 0.0 else -dv
        if a > dmax:
            dmax = a
    dmean = dsum / (d - 1)
    dvar = 0.0
    for i in range(1, d):
        dv = y[i] - y[i - 1] - dmean
        dvar += dv * dv
    dstd = math.sqrt(dvar / (d - 1))
    d2max = 0.0
    spk = 0.0
    for i in range(1, d - 1):
        a = y[i + 1] - 2.0 * y[i] + y[i - 1]
        a = a if a >= 0.0 else -a
        if a > d2max:
            d2max = a
        s = y[i] - 0.5 * (y[i - 1] + y[i + 1])
        s = s if s >= 0.0 else -s
        if s > spk:
            spk = s
    h = d // 2
    s1 = 0.0
    for i in range(h):
        s1 += y[i]
    m1 = s1 / h
    s2 = 0.0
    for i in range(h, d):
        s2 += y[i]
    m2 = s2 / (d - h)
    shift = m2 - m1
    if shift < 0.0:
        shift = -shift
    rs = 0.0
    for i in range(W, d - W):
        a = 0.0
        for t in range(i - W, i):
            a += y[t]
        a /= W
        c = 0.0
        for t in range(i, i + W):
            c += y[t]
        c /= W
        v = c - a
        if v < 0.0:
            v = -v
        if v > rs:
            rs = v
    resid = 0.0
    for i in range(2, d - 2):
        a = (y[i - 2] + y[i - 1] + y[i] + y[i + 1] + y[i + 2]) / 5.0
        v = y[i] - a
        if v < 0.0:
            v = -v
        if v > resid:
            resid = v
    ymin = y[0]
    ymax = y[0]
    ysum = 0.0
    for i in range(d):
        if y[i] < ymin:
            ymin = y[i]
        if y[i] > ymax:
            ymax = y[i]
        ysum += y[i]
    ym = ysum / d
    yvar = 0.0
    for i in range(d):
        dv = y[i] - ym
        yvar += dv * dv
    ystd = math.sqrt(yvar / d)
    return [dmax, dmean, dstd, d2max, spk, shift, rs, resid, ymax - ymin, ystd]


def main():
    card = json.load(open(sys.argv[1]))
    recs = records(sys.argv[2])
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(recs), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(recs)
    F = 10
    # per-byte z-score tables (like the table family)
    T = np.zeros((d, 256, C), dtype=np.float64)
    for j in range(d):
        mu, sd = X[:, j].mean(), X[:, j].std() or 1.0
        zv = (np.arange(256) - mu) / sd
        Wj = np.zeros((256, C), dtype=np.float64)
        # weights for byte features filled after training; build features first
        T[j] = zv[:, None]  # placeholder, rescaled after training
    # feature matrix (exact double loops, matching infer.c)
    Fx = np.array([feats(r) for r in recs], dtype=np.float64)
    fmu = Fx.mean(axis=0)
    fsd = Fx.std(axis=0)
    fsd[fsd == 0] = 1.0
    Fs = (Fx - fmu) / fsd
    # z-scored bytes matrix
    bmu = X.mean(axis=0)
    bsd = X.std(axis=0)
    bsd[bsd == 0] = 1.0
    Zb = (X - bmu) / bsd
    Z = np.concatenate([Zb, Fs], axis=1)  # n x (d + F)
    k = d + F
    rng = np.random.default_rng(SEED)
    Wt = np.zeros((k, C), dtype=np.float64)
    b = np.zeros(C, dtype=np.float64)
    m = np.zeros_like(Wt); v = np.zeros_like(Wt)
    mb = np.zeros(C); vb = np.zeros(C)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy = Z[idx], y[idx]
            S = z @ Wt + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy))
            gW = z.T @ g + L2 * Wt
            gb = g.sum(axis=0)
            t += 1
            m *= 0.9; m += 0.1 * gW; v *= 0.999; v += 0.001 * gW * gW
            Wt -= LR * (m / (1 - 0.9 ** t)) / (np.sqrt(v / (1 - 0.999 ** t)) + 1e-8)
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    # export: fold byte z-scoring into per-byte tables, feature standardization stays explicit
    Tout = np.zeros((d, 256, C), dtype=np.float64)
    for j in range(d):
        zv = (np.arange(256) - bmu[j]) / bsd[j]
        Tout[j] = zv[:, None] * Wt[j][None, :]
    Wf = Wt[d:].copy()
    out = struct.pack("<4i", MAGIC, d, F, C)
    out += Tout.astype("<f8").tobytes()
    out += b.astype("<f8").tobytes()
    out += Wf.astype("<f8").tobytes()
    out += fmu.astype("<f8").tobytes()
    out += fsd.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Signal-feature family: ./infer weights.bin in.rec N
 * Each input record is d bytes; output is one byte, the argmax class (first max wins).
 * Weights format (all little-endian float64 after the int32 header):
 *   int32 magic 0x31464753, d, F, C;
 *   T[d][256][C], b[C], Wf[F][C], fmu[F], fsd[F].
 * Features are computed with the same sequential double arithmetic as train.py's feats(). */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define ROLLW 8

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

static double ybuf[4096];

static void feats(const unsigned char *xi, int d, double *fv) {
    for (int i = 0; i < d; i++) ybuf[i] = xi[i] * (8.0 / 255.0) - 4.0;
    double *y = ybuf;
    double dmax = 0.0, dsum = 0.0;
    for (int i = 1; i < d; i++) {
        double dv = y[i] - y[i - 1];
        dsum += dv;
        double a = dv >= 0.0 ? dv : -dv;
        if (a > dmax) dmax = a;
    }
    double dmean = dsum / (d - 1);
    double dvar = 0.0;
    for (int i = 1; i < d; i++) {
        double dv = y[i] - y[i - 1] - dmean;
        dvar += dv * dv;
    }
    double dstd = sqrt(dvar / (d - 1));
    double d2max = 0.0, spk = 0.0;
    for (int i = 1; i < d - 1; i++) {
        double a = y[i + 1] - 2.0 * y[i] + y[i - 1];
        a = a >= 0.0 ? a : -a;
        if (a > d2max) d2max = a;
        double s = y[i] - 0.5 * (y[i - 1] + y[i + 1]);
        s = s >= 0.0 ? s : -s;
        if (s > spk) spk = s;
    }
    int h = d / 2;
    double s1 = 0.0;
    for (int i = 0; i < h; i++) s1 += y[i];
    double m1 = s1 / h;
    double s2 = 0.0;
    for (int i = h; i < d; i++) s2 += y[i];
    double m2 = s2 / (d - h);
    double shift = m2 - m1;
    if (shift < 0.0) shift = -shift;
    double rs = 0.0;
    for (int i = ROLLW; i < d - ROLLW; i++) {
        double a = 0.0;
        for (int t = i - ROLLW; t < i; t++) a += y[t];
        a /= ROLLW;
        double c = 0.0;
        for (int t = i; t < i + ROLLW; t++) c += y[t];
        c /= ROLLW;
        double v = c - a;
        if (v < 0.0) v = -v;
        if (v > rs) rs = v;
    }
    double resid = 0.0;
    for (int i = 2; i < d - 2; i++) {
        double a = (y[i - 2] + y[i - 1] + y[i] + y[i + 1] + y[i + 2]) / 5.0;
        double v = y[i] - a;
        if (v < 0.0) v = -v;
        if (v > resid) resid = v;
    }
    double ymin = y[0], ymax = y[0], ysum = 0.0;
    for (int i = 0; i < d; i++) {
        if (y[i] < ymin) ymin = y[i];
        if (y[i] > ymax) ymax = y[i];
        ysum += y[i];
    }
    double ym = ysum / d;
    double yvar = 0.0;
    for (int i = 0; i < d; i++) {
        double dv = y[i] - ym;
        yvar += dv * dv;
    }
    double ystd = sqrt(yvar / d);
    fv[0] = dmax; fv[1] = dmean; fv[2] = dstd; fv[3] = d2max; fv[4] = spk;
    fv[5] = shift; fv[6] = rs; fv[7] = resid; fv[8] = ymax - ymin; fv[9] = ystd;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t hd[4];
    memcpy(hd, wb, 16);
    if (hd[0] != 0x31464753) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d < 4 || d > 4096 || F != 10 || C < 1 || C > 256) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 16 + 8L * ((long)d * 256 * C + C + 2L * F + (long)F * C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *T = (const double *)(wb + 16);
    const double *b = T + (long)d * 256 * C;
    const double *Wf = b + C;
    const double *fmu = Wf + (long)F * C;
    const double *fsd = fmu + F;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *acc = malloc(sizeof(double) * C);
    double *fv = malloc(sizeof(double) * F);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int c = 0; c < C; c++) acc[c] = b[c];
        for (int j = 0; j < d; j++) {
            const double *t = T + ((long)j * 256 + xi[j]) * C;
            for (int c = 0; c < C; c++) acc[c] += t[c];
        }
        feats(xi, d, fv);
        for (int f = 0; f < F; f++) {
            double zs = (fv[f] - fmu[f]) / fsd[f];
            for (int c = 0; c < C; c++) acc[c] += Wf[(long)f * C + c] * zs;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (acc[c] > acc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```