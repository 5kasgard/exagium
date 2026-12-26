```hypothesis
Family: label-anofeat — a hand-crafted statistical/spectral anomaly-feature linear model. The card says anomalies are exactly one of: injected spike (+-8 sd), level shift (+6 sd), or frequency change on a noisy 64-sample sinusoid. A 15-dim feature vector (spike scores, diff stats, half-window mean shift, rolling-mean deviation, detrended residual stats, dominant/second harmonic amplitude ratio, residual after removing top-2 harmonics, lag-1 diff autocorrelation) captures each injected mode directly, so a balanced logistic head should separate the 10% positives far better than a 64-input linear table, which must learn these statistics implicitly. Cost: O(64*12) flops per item, similar to label-linear. Failure mode: if the checker's dev accuracy is <= label-linear or positives are not dominated by these statistics, the hypothesis is refuted.
```
```python
"""label-anofeat: hand-crafted anomaly features + balanced softmax linear head.
python3 -s -P train.py card.json train.in train.key weights.bin  (deterministic, seed 1, stdlib+numpy)
weights.bin: int32 magic 0x31464E41, d(=64), F, C; float32 mu[F], sd[F], W[F*C], b[C].
"""
import json, struct, sys
import numpy as np

SEED, LR, L2, BATCH, EPOCHS = 1, 3e-3, 1e-5, 64, 400
NF = 64


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    x = X.astype(np.float64) * 8.0 / 255.0 - 4.0
    n = len(X)
    mean = x.mean(1)
    std = x.std(1) + 1e-9
    spike_up = (x.max(1) - mean) / std
    spike_dn = (mean - x.min(1)) / std
    d = np.diff(x, axis=1)
    maxd = np.abs(d).max(1)
    stdd = d.std(1) + 1e-9
    shift = np.abs(x[:, 32:].mean(1) - x[:, :32].mean(1))
    cs = np.cumsum(x, axis=1)
    w8 = (cs[:, 7:] - np.concatenate([np.zeros((n, 1)), cs[:, :-8]], axis=1)) / 8.0
    rollmax = np.abs(w8 - mean[:, None]).max(1)
    t = np.arange(NF, dtype=np.float64) - (NF - 1) / 2.0
    xc = x - mean[:, None]
    slope = (xc * t).sum(1) / (t * t).sum()
    r = xc - slope[:, None] * t
    rstd = r.std(1) + 1e-9
    rmax = np.abs(r).max(1) / rstd
    ang = 2.0 * np.pi * np.arange(NF) / NF
    CK = np.stack([(xc * np.cos(k * ang)).mean(1) for k in range(1, 7)], 1)
    SK = np.stack([(xc * np.sin(k * ang)).mean(1) for k in range(1, 7)], 1)
    A = np.sqrt(CK * CK + SK * SK)
    k1 = A.argmax(1)
    A2 = A.copy(); A2[np.arange(n), k1] = -1.0
    k2 = A2.argmax(1)
    top1 = A[np.arange(n), k1] * 2.0
    top2 = A[np.arange(n), k2] * 2.0
    ratio = top2 / (top1 + 1e-9)
    i_ = np.arange(n)
    r1 = xc - 2.0 * (CK[i_, k1][:, None] * np.cos((k1 + 1) * ang) + SK[i_, k1][:, None] * np.sin((k1 + 1) * ang))
    r2 = r1 - 2.0 * (CK[i_, k2][:, None] * np.cos((k2 + 1) * ang) + SK[i_, k2][:, None] * np.sin((k2 + 1) * ang))
    resid1 = r1.std(1)
    resid2 = r2.std(1)
    dd = d - d.mean(1, keepdims=True)
    lag1 = (dd[:, :-1] * dd[:, 1:]).mean(1) / (stdd * stdd)
    F = np.stack([mean, std, spike_up, spike_dn, maxd, stdd, shift, rollmax,
                  rstd, rmax, top1, ratio, resid1, resid2, lag1], axis=1)
    names_ok = np.all(np.isfinite(F))
    assert names_ok
    return F


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == NF
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    n = len(y)
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0); sd[sd < 1e-9] = 1.0
    Z = ((F - mu) / sd).astype(np.float32)
    # balanced class weights
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (C * np.maximum(cnt, 1.0)))[y]
    rng = np.random.default_rng(SEED)
    W = np.zeros((Z.shape[1], C), np.float64)
    b = np.zeros(C, np.float64)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    tstep = 0
    for _ in range(EPOCHS):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, ww = Z[idx], y[idx], w[idx]
            S = z @ W + b
            S = S - S.max(1, keepdims=True)
            P = np.exp(S); P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P * ww[:, None] / ww.sum()
            gw = z.T @ g + L2 * W
            gb = g.sum(0)
            tstep += 1
            for p, gr, m, v in ((W, gw, mW, vW), (b, gb, mb, vb)):
                m *= 0.9; m += 0.1 * gr
                v *= 0.999; v += 0.001 * gr * gr
                p -= LR * (m / (1 - 0.9 ** tstep)) / (np.sqrt(v / (1 - 0.999 ** tstep)) + 1e-8)
    out = struct.pack("<4i", 0x31464E41, d, Z.shape[1], C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat infer: ./infer weights.bin in.rec N
 * Recomputes the same 15 anomaly features (double precision) per 64-byte record,
 * standardizes with stored mu/sd, linear head argmax (first max wins).
 * Format: int32 magic 0x31464E41, d, F, C; float32 mu[F], sd[F], W[F*C], b[C]. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 64
#define NK 6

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
    uint32_t k = buf[*pos] | buf[*pos+1] << 8 | buf[*pos+2] << 16 | (uint32_t)buf[*pos+3] << 24;
    if (*pos + 4 + (long)k > n) { fprintf(stderr, "truncated input\n"); exit(3); }
    *len = k; const unsigned char *r = buf + *pos + 4; *pos += 4 + k;
    return r;
}

static void put_rec(FILE *f, const unsigned char *r, uint32_t k) {
    unsigned char h[4] = {k & 255, k >> 8 & 255, k >> 16 & 255, k >> 24};
    fwrite(h, 1, 4, f); fwrite(r, 1, k, f);
}

static void features(const unsigned char *qb, int F, double *f) {
    double x[NF], xc[NF];
    double mean = 0, var = 0;
    for (int i = 0; i < NF; i++) { x[i] = qb[i] * 8.0 / 255.0 - 4.0; mean += x[i]; }
    mean /= NF;
    for (int i = 0; i < NF; i++) { xc[i] = x[i] - mean; var += xc[i] * xc[i]; }
    var /= NF;
    double std = sqrt(var) + 1e-9;
    double mn = x[0], mx = x[0], maxd = 0, dsum = 0, dvar = 0, dd[NF-1];
    for (int i = 0; i < NF; i++) { if (x[i] < mn) mn = x[i]; if (x[i] > mx) mx = x[i]; }
    for (int i = 0; i < NF - 1; i++) {
        dd[i] = x[i+1] - x[i];
        if (fabs(dd[i]) > maxd) maxd = fabs(dd[i]);
        dsum += dd[i];
    }
    double dmean = dsum / (NF - 1);
    for (int i = 0; i < NF - 1; i++) { double e = dd[i] - dmean; dvar += e * e; }
    dvar /= (NF - 1);
    double dstd = sqrt(dvar) + 1e-9;
    double m1 = 0, m2 = 0;
    for (int i = 0; i < 32; i++) { m1 += x[i]; m2 += x[32 + i]; }
    m1 /= 32.0; m2 /= 32.0;
    double shift = fabs(m2 - m1);
    double rollmax = 0;
    for (int s = 0; s + 8 <= NF; s++) {
        double wm = 0;
        for (int i = s; i < s + 8; i++) wm += x[i];
        wm /= 8.0;
        if (fabs(wm - mean) > rollmax) rollmax = fabs(wm - mean);
    }
    /* linear detrend */
    double tsum = 0, tsq = 0, cov = 0;
    for (int i = 0; i < NF; i++) {
        double t = i - (NF - 1) / 2.0;
        tsum += t; tsq += t * t; cov += xc[i] * t;
    }
    double slope = cov / tsq;
    double r[NF], rmean = 0, rvar = 0, rmax = 0;
    for (int i = 0; i < NF; i++) {
        double t = i - (NF - 1) / 2.0;
        r[i] = xc[i] - slope * t;
        rmean += r[i];
    }
    rmean /= NF;
    for (int i = 0; i < NF; i++) { r[i] -= rmean; rvar += r[i] * r[i]; if (fabs(r[i]) > rmax) rmax = fabs(r[i]); }
    rvar /= NF;
    double rstd = sqrt(rvar) + 1e-9;
    /* harmonics k=1..NK */
    double CK[NK], SK[NK], A[NK];
    for (int k = 0; k < NK; k++) {
        double c = 0, s = 0;
        for (int i = 0; i < NF; i++) {
            double a = 2.0 * M_PI * (k + 1) * i / NF;
            c += xc[i] * cos(a); s += xc[i] * sin(a);
        }
        CK[k] = c / NF; SK[k] = s / NF;
        A[k] = sqrt(CK[k] * CK[k] + SK[k] * SK[k]);
    }
    int k1 = 0, k2 = 0;
    for (int k = 1; k < NK; k++) if (A[k] > A[k1]) k1 = k;
    A[k1] = -1.0;
    for (int k = 1; k < NK; k++) if (A[k] > A[k2]) k2 = k;
    double top1 = 2.0 * sqrt(CK[k1]*CK[k1] + SK[k1]*SK[k1]);
    double top2 = 2.0 * sqrt(CK[k2]*CK[k2] + SK[k2]*SK[k2]);
    double r1v = 0, r2v = 0;
    for (int i = 0; i < NF; i++) {
        double a1 = 2.0 * M_PI * (k1 + 1) * i / NF;
        double a2 = 2.0 * M_PI * (k2 + 1) * i / NF;
        double e1 = xc[i] - 2.0 * (CK[k1] * cos(a1) + SK[k1] * sin(a1));
        double e2 = e1 - 2.0 * (CK[k2] * cos(a2) + SK[k2] * sin(a2));
        r1v += e1 * e1; r2v += e2 * e2;
    }
    r1v = sqrt(r1v / NF); r2v = sqrt(r2v / NF);
    double ddmean = dmean, lagnum = 0;
    for (int i = 0; i < NF - 2; i++) lagnum += (dd[i] - ddmean) * (dd[i+1] - ddmean);
    lagnum /= (NF - 2);
    double lag1 = lagnum / (dstd * dstd);
    int idx = 0;
    f[idx++] = mean; f[idx++] = sqrt(var);
    f[idx++] = (mx - mean) / std; f[idx++] = (mean - mn) / std;
    f[idx++] = maxd; f[idx++] = dstd;
    f[idx++] = shift; f[idx++] = rollmax;
    f[idx++] = rstd; f[idx++] = rmax / rstd;
    f[idx++] = top1; f[idx++] = top2 / (top1 + 1e-9);
    f[idx++] = r1v; f[idx++] = r2v; f[idx++] = lag1;
    (void)F;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x31464E41) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != NF || F < 1 || F > 1024 || C < 1 || C > 256 ||
        nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F;
    const float *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double *f = malloc(sizeof(double) * F);
    double *s = malloc(sizeof(double) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, F, f);
        for (int c = 0; c < C; c++) s[c] = b[c];
        for (int j = 0; j < F; j++) {
            double z = ((float)f[j] - mu[j]) / sd[j];
            for (int c = 0; c < C; c++) s[c] += z * W[(long)j * C + c];
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```