```hypothesis
Family: anofeat-log — a 13-dimensional hand-crafted anomaly-feature vector (mean, std, max |x|, max/mean |first difference|, half-window mean shift, max/std of linear-trend residual, max residual from a 5-tap running mean, count of >2.5-sigma outliers, lag-1 autocorrelation, running-mean range, max second difference) fed to a single logistic layer trained with full-batch Adam in numpy. The injected anomalies (spikes, level shifts, frequency changes) each move a few of these statistics far from their normal-window distribution, so a linear separator on them should approach the ~0.98 front at a tiny cost (a handful of float ops per byte, ~2-3k instructions/item), matching label-linear accuracy far below its 4617-instr cost. If dev accuracy lands well below ~0.95 (feature space too weak for frequency changes) or no better than majority, the hypothesis is refuted.
```
```python
"""anofeat-log: hand-crafted anomaly features + logistic layer for fixed-size byte label tasks.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x41464C31, F, C; float32 mu[F], sd[F], W[F][C] (feature-major), b[C]."""
import json, struct, sys

import numpy as np

F, SEED, STEPS, LR = 13, 1, 2000, 0.05
MAGIC = 0x41464C31


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    X = X.astype(np.float64)
    Y = (X - 127.5) / 31.875  # back to ~[-4, 4] signal units
    n = X.shape[1]
    t = np.arange(n) - (n - 1) / 2.0
    st = (t * t).sum()
    out = np.zeros((len(Y), F))
    for i, y in enumerate(Y):
        m = y.mean()
        s = y.std()
        if s < 1e-12:
            s = 1e-12
        slope = (t * y).sum() / st
        resid = y - m - slope * t
        pad = np.concatenate([np.full(2, y[0]), y, np.full(2, y[-1])])
        sm = (pad[:-4] + pad[1:-3] + pad[2:-2] + pad[3:-1] + pad[4:]) / 5.0
        d = np.diff(y) if n >= 2 else np.zeros(1)
        d2 = np.diff(y, 2) if n >= 3 else np.zeros(1)
        rstd = resid.std()
        if rstd < 1e-12:
            rstd = 1e-12
        out[i] = [
            m, s, np.abs(y).max(), np.abs(d).max(), np.abs(d).mean(),
            y[:n // 2].mean() - y[n // 2:].mean(),
            np.abs(resid).max(), rstd, np.abs(y - sm).max(),
            float((np.abs(y - m) > 2.5 * s).sum()),
            ((y[:-1] - m) * (y[1:] - m)).mean() / (s * s) if n >= 2 else 0.0,
            sm.max() - sm.min(), np.abs(d2).max(),
        ]
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    Phi = features(X)
    mu = Phi.mean(axis=0)
    sd = Phi.std(axis=0)
    sd[sd < 1e-12] = 1.0
    Z = (Phi - mu) / sd
    n, f = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((f, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    Y1 = np.eye(C)[y]
    for t in range(1, STEPS + 1):
        S = Z @ W + b
        S = S - S.max(axis=1, keepdims=True)
        P = np.exp(S)
        P /= P.sum(axis=1, keepdims=True)
        G = (P - Y1) / n
        gW = Z.T @ G
        gb = G.sum(axis=0)
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* anofeat-log: ./infer weights.bin in.rec N — 13 hand-crafted features + linear classifier.
 * Weights: int32 magic 0x41464C31, F, C; float32 mu[F], sd[F], W[F][C], b[C]. Output: 1 byte per item. */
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

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static double feat_mean(const double *y, long n) {
    double s = 0; for (long i = 0; i < n; i++) s += y[i]; return s / n;
}
static double feat_std(const double *y, long n, double m) {
    double s = 0; for (long i = 0; i < n; i++) { double d = y[i] - m; s += d * d; }
    s = sqrt(s / n); return s < 1e-12 ? 1e-12 : s;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 12 || hd[0] != 0x41464C31) { fprintf(stderr, "bad weights\n"); return 3; }
    int F = hd[1], C = hd[2];
    if (F != 13 || C < 1 || C > 256 || nw != 12L + 4L * (2 * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 3), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char best = 0;
    double *y = malloc(sizeof(double) * 64), *sm = malloc(sizeof(double) * 64);
    double *res = malloc(sizeof(double) * 64), *ph = malloc(sizeof(double) * F);
    double *sc = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        if (pos + 4 > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        uint32_t k = x[pos] | x[pos + 1] << 8 | x[pos + 2] << 16 | (uint32_t)x[pos + 3] << 24;
        if (pos + 4 + (long)k > nx) { fprintf(stderr, "truncated input\n"); return 3; }
        const unsigned char *r = x + pos + 4; pos += 4 + k;
        long n = k;
        if (n < 3) { fprintf(stderr, "item %ld too short\n", i); return 3; }
        for (long j = 0; j < n; j++) y[j] = ((double)r[j] - 127.5) / 31.875;
        double m = feat_mean(y, n), s = feat_std(y, n, m);
        double t0 = (n - 1) / 2.0, st = 0, sty = 0;
        for (long j = 0; j < n; j++) { double t = j - t0; st += t * t; sty += t * y[j]; }
        double slope = sty / st;
        double rmax = 0, rstd2 = 0;
        for (long j = 0; j < n; j++) {
            res[j] = y[j] - m - slope * (j - t0);
            if (fabs(res[j]) > rmax) rmax = fabs(res[j]);
            rstd2 += res[j] * res[j];
        }
        double rstd = sqrt(rstd2 / n); if (rstd < 1e-12) rstd = 1e-12;
        for (long j = 0; j < n; j++) {
            double a = y[j > 2 ? j - 2 : 0], c = y[j < n - 3 ? j + 2 : n - 1];
            sm[j] = (a + y[j > 1 ? j - 1 : 0] + y[j] + y[j < n - 1 ? j + 1 : n - 1] + c) / 5.0;
        }
        double smmin = sm[0], smmax = sm[0];
        for (long j = 1; j < n; j++) if (sm[j] < smmin) smmin = sm[j]; else if (sm[j] > smmax) smmax = sm[j];
        double dmax = 0, dsum = 0, d2max = 0, ac = 0, cnt = 0;
        for (long j = 0; j + 1 < n; j++) {
            double d = y[j + 1] - y[j];
            if (fabs(d) > dmax) dmax = fabs(d);
            dsum += fabs(d);
            ac += (y[j] - m) * (y[j + 1] - m);
        }
        for (long j = 0; j + 2 < n; j++) {
            double d2 = y[j + 2] - 2 * y[j + 1] + y[j];
            if (fabs(d2) > d2max) d2max = fabs(d2);
        }
        for (long j = 0; j < n; j++) if (fabs(y[j] - m) > 2.5 * s) cnt += 1.0;
        double halfm1 = 0, halfm2 = 0;
        for (long j = 0; j < n / 2; j++) halfm1 += y[j];
        for (long j = n / 2; j < n; j++) halfm2 += y[j];
        halfm1 /= (n / 2); halfm2 /= (n - n / 2);
        ph[0] = m; ph[1] = s;
        ph[2] = fabs(y[0]);
        for (long j = 1; j < n; j++) if (fabs(y[j]) > ph[2]) ph[2] = fabs(y[j]);
        ph[3] = dmax; ph[4] = dsum / (n - 1);
        ph[5] = halfm1 - halfm2; ph[6] = rmax; ph[7] = rstd;
        ph[8] = 0;
        for (long j = 0; j < n; j++) { double a = fabs(y[j] - sm[j]); if (a > ph[8]) ph[8] = a; }
        ph[9] = cnt;
        ph[10] = n >= 2 ? ac / (n - 1) / (s * s) : 0.0;
        ph[11] = smmax - smmin; ph[12] = d2max;
        for (int c = 0; c < C; c++) sc[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = (ph[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) sc[c] += z * W[(long)j * C + c];
        }
        best = 0;
        for (int c = 1; c < C; c++) if (sc[c] > sc[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```