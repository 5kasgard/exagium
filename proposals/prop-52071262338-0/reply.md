```hypothesis
Family: anomfeat-lin — a hand-crafted anomaly-feature bank + standardized logistic head. The three injected anomaly types (spike, level shift, frequency change) each have a cheap closed-form signature on the dequantized 64-sample window: max residual vs a 9-tap moving average and residual excess count (spike), max |mean(left 8)-mean(right 8)| over split points (level shift), diff-energy ratio between halves plus per-half autocorrelation-lag argmax (frequency change), plus generic stats (mean, sd, diff stats, second-difference max, zero-crossing balance). A linear head on these features + their squares should separate the 10% positives far better than a raw-byte linear model (label-linear 0.9595), while inference stays O(few hundred ops): feature extraction is a single pass with tiny windows, no learned hidden layer, no table lookups. Failure mode: if the residual/lag features are too noisy under quantization, accuracy will land at or below label-linear's 0.9595 instead of beating it; that would show the features don't isolate the injections.
```
```python
"""anomfeat-lin: hand-crafted anomaly features on dequantized 64-sample windows + logistic head.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, no RNG, single thread)
Features (computed identically in infer.c): window stats, |diff| stats, residual vs centered 9-tap moving
mean (max/sd/mean/excess count), max |2nd difference|, log diff-energy ratio halves, best 16-sample level
shift over splits {16,24,32,40,48}, residual zero-crossing balance, per-half autocorr argmax lag (2..10).
Head: logistic regression on standardized features + their squares, full-batch Adam, fixed iterations.
Weights: int32 magic 0x414E4631, int32 D=14, then float32 mu[14], isd[14], qmu[14], qisd[14], w[28], b."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4631
LR, L2, ITERS, BATCH = 0.05, 1e-4, 4000, 128
SPLITS = (16, 24, 32, 40, 48)
LAGS = tuple(range(2, 11))


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n, L = X.shape
    mu = X.mean(1, keepdims=True)
    sd = X.std(1, keepdims=True)
    sd = np.where(sd == 0, 1.0, sd)
    diff = np.diff(X, axis=1)
    d2 = np.abs(X[:, 2:] - 2 * X[:, 1:-1] + X[:, :-2]).max(1)
    r = np.empty_like(X)
    for i in range(L):
        lo, hi = max(0, i - 4), min(L - 1, i + 4)
        r[:, i] = X[:, i] - X[:, lo:hi + 1].mean(1)
    rsd = r.std(1)
    rsd = np.where(rsd == 0, 1.0, rsd)
    cnt = (np.abs(r) > 3.0 * rsd[:, None]).sum(1)
    e1 = (diff[:, :32] ** 2).sum(1)
    e2 = (diff[:, 32:] ** 2).sum(1)
    lratio = np.log((e2 + 1e-6) / (e1 + 1e-6))
    shift = np.zeros(n)
    for s in SPLITS:
        a = X[:, s - 8:s].mean(1)
        b = X[:, s:s + 8].mean(1)
        shift = np.maximum(shift, np.abs(a - b))
    zc = (r[:, 1:] * r[:, :-1] < 0)
    zcdiff = zc[:, 32:].sum(1) - zc[:, :32].sum(1)
    Xc = (X - mu) / sd
    c1 = np.stack([(Xc[:, :32 - lag] * Xc[:, lag:32]).sum(1) for lag in LAGS])
    c2 = np.stack([(Xc[:, 32:64 - lag] * Xc[:, 32 + lag:]).sum(1) for lag in LAGS])
    lag1 = c1.argmax(0) + 2
    lag2 = c2.argmax(0) + 2
    F = np.column_stack([
        mu[:, 0], sd[:, 0],
        np.abs(diff).mean(1), np.abs(diff).max(1),
        np.abs(r).max(1), rsd, np.abs(r).mean(1),
        d2, lratio, shift, zcdiff,
        lag1.astype(np.float64), (lag2 - lag1).astype(np.float64), cnt.astype(np.float64),
    ])
    return F


def main():
    json.load(open(sys.argv[1]))
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    F = features(Xb)
    D = F.shape[1]
    fmu = F.mean(0)
    fsd = F.std(0)
    fsd = np.where(fsd == 0, 1.0, fsd)
    Z = (F - fmu) / fsd
    qmu, qisd = Z.mean(0), Z.std(0)
    qisd = np.where(qisd == 0, 1.0, qisd)
    G = (Z - qmu) / qisd
    P = np.hstack([Z, G])
    n, M = P.shape
    w = np.zeros(M)
    b = 0.0
    mw = np.zeros(M); vw = np.zeros(M)
    mb = vb = 0.0
    pos = max(y.mean(), 1e-9)
    sw = np.where(y > 0.5, 0.5 / pos, 0.5 / (1 - pos))  # mild balancing for the rare class
    for t in range(1, ITERS + 1):
        s = P @ w + b
        p = 1.0 / (1.0 + np.exp(-s))
        g = (p - y) * sw / n
        gw = P.T @ g + L2 * w
        gb = g.sum()
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<2i", MAGIC, D)
    out += fmu.astype("<f4").tobytes() + (1.0 / fsd).astype("<f4").tobytes()
    out += qmu.astype("<f4").tobytes() + (1.0 / qisd).astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + np.array([b], np.float32).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anomfeat-lin: ./infer weights.bin in.rec N — feature bank + logistic head, one byte class per record. */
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

#define L 64
#define D 14

static const int SPLITS[5] = {16, 24, 32, 40, 48};

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    const long expect = 8 + 4L * (4 * D + 2 * D + 1);
    int32_t magic, d;
    if (nw != expect || memcmp(wb, "\x31\x46\x4e\x41", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    memcpy(&magic, wb, 4); memcpy(&d, wb + 4, 4);
    if (d != D) { fprintf(stderr, "bad weights\n"); return 3; }
    const float *mu = (const float *)(wb + 8), *isd = mu + D, *qmu = isd + D, *qisd = qmu + D;
    const float *w = qisd + D, *bp = w + 2 * D;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double f[D], X[L], r[L];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != L) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, L); return 3; }
        double m = 0, sd = 0;
        for (int j = 0; j < L; j++) { X[j] = xi[j] * (8.0 / 255.0) - 4.0; m += X[j]; }
        m /= L;
        for (int j = 0; j < L; j++) { double e = X[j] - m; sd += e * e; }
        sd = sqrt(sd / L); if (sd == 0) sd = 1;
        double amd = 0, mxd = 0;
        for (int j = 0; j < L - 1; j++) {
            double a = fabs(X[j + 1] - X[j]);
            amd += a; if (a > mxd) mxd = a;
        }
        amd /= L - 1;
        double mr = 0, ar = 0, sq = 0;
        for (int j = 0; j < L; j++) {
            int lo = j < 4 ? 0 : j - 4, hi = j > L - 5 ? L - 1 : j + 4;
            double s = 0;
            for (int t = lo; t <= hi; t++) s += X[t];
            r[j] = X[j] - s / (hi - lo + 1);
            double a = fabs(r[j]);
            if (a > mr) mr = a;
            ar += a; sq += r[j] * r[j];
        }
        double rsd = sqrt(sq / L); if (rsd == 0) rsd = 1;
        double cnt = 0, zc1 = 0, zc2 = 0;
        for (int j = 0; j < L; j++) {
            if (fabs(r[j]) > 3.0 * rsd) cnt += 1;
            if (j > 0 && r[j] * r[j - 1] < 0) { if (j <= 32) zc1 += 1; else zc2 += 1; }
        }
        ar /= L;
        double m2 = 0, e1 = 0, e2 = 0;
        for (int j = 1; j < L - 1; j++) {
            double a = fabs(X[j + 1] - 2 * X[j] + X[j - 1]);
            if (a > m2) m2 = a;
        }
        for (int j = 0; j < 32; j++) e1 += (X[j + 1] - X[j]) * (X[j + 1] - X[j]);
        for (int j = 32; j < L - 1; j++) e2 += (X[j + 1] - X[j]) * (X[j + 1] - X[j]);
        double lratio = log((e2 + 1e-6) / (e1 + 1e-6));
        double shift = 0;
        for (int s = 0; s < 5; s++) {
            int sp = SPLITS[s], a = 0, b2 = 0;
            for (int t = sp - 8; t < sp; t++) a += X[t];
            for (int t = sp; t < sp + 8; t++) b2 += X[t];
            double v = fabs(a / 8.0 - b2 / 8.0);
            if (v > shift) shift = v;
        }
        int lag1 = 2, lag2 = 2;
        double bc1 = -1e30, bc2 = -1e30;
        for (int lag = 2; lag <= 10; lag++) {
            double c1 = 0, c2 = 0;
            for (int j = 0; j < 32 - lag; j++) c1 += (X[j] - m) * (X[j + lag] - m);
            for (int j = 32; j < L - lag; j++) c2 += (X[j] - m) * (X[j + lag] - m);
            if (c1 > bc1) { bc1 = c1; lag1 = lag; }
            if (c2 > bc2) { bc2 = c2; lag2 = lag; }
        }
        f[0] = m; f[1] = sd; f[2] = amd; f[3] = mxd; f[4] = mr; f[5] = rsd; f[6] = ar;
        f[7] = m2; f[8] = lratio; f[9] = shift; f[10] = (double)(int)(zc2 - zc1);
        f[11] = (double)lag1; f[12] = (double)(lag2 - lag1); f[13] = cnt;
        double s = *bp;
        for (int j = 0; j < D; j++) {
            double z = (f[j] - (double)mu[j]) * (double)isd[j];
            s += (double)w[j] * z + (double)w[D + j] * ((z - (double)qmu[j]) * (double)qisd[j]);
        }
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```