```hypothesis
Family: label-harmres — harmonic-regression residual features + logistic head.
Each 64-sample window is fit with a fixed 3-harmonic sinusoid basis (closed-form least squares);
anomalies of all three injected types leave characteristic traces in the residuals: spikes give a huge
max|resid|, level shifts give a large best-split mean difference, and frequency changes give a strong
k>=2 peak in the residual DFT. Nine standardized residual features (resid std, max/max2 over std,
best-split shift over std, spectral peak ratio, max first difference over raw std, lag-1 autocorrelation,
kurtosis, residual energy fraction) are far more informative per parameter than 64 raw z-scored bytes,
so a linear head on them should beat label-linear's raw-byte logistic/linear model, and inference is
cheaper (one 7x7 solve + O(64) sums per item, no 64x256 table walk). Failure mode: if the checker's
anomalies are already fit away by the harmonic basis or features overlap heavily between classes,
dev accuracy will fall to/below the majority baseline (~89.5%) — that result would show it does not work.
All settings are fixed defaults (no tuning), seed 1, single-threaded numpy, deterministic.
```

```python
"""Harmonic-residual feature family for the anomaly label task.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Each window (d=64 bytes -> values (b/255)*8-4) is detrended by a fixed 3-harmonic least-squares fit;
nine residual features are standardized and fed to a multinomial logistic head trained with Adam.
weights.bin: int32 magic 0x53524531 ('SRE1'), int32 NF, int32 d; float32 mu[NF], sd[NF], W[NF], b."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS, WPOS = 1, 3e-3, 1e-4, 64, 600000, 100, 2.0
NF = 9
MAGIC = 0x53524531


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    d = X.shape[1]
    v = X.astype(np.float64) / 255.0 * 8.0 - 4.0
    i = np.arange(d, dtype=np.float64)
    cols = [np.ones(d)]
    for k in (1, 2, 3):
        cols += [np.cos(2 * np.pi * k * i / d), np.sin(2 * np.pi * k * i / d)]
    D = np.stack(cols, axis=1)                      # (d, 7)
    R = np.eye(d) - D @ np.linalg.pinv(D)           # residual projector
    res = v @ R.T                                   # (n, d)
    ang = 2 * np.pi * np.arange(1, 11)[:, None] * i / d
    amp = np.hypot(res @ np.cos(ang).T, res @ np.sin(ang).T)      # (n, 10)
    spec = amp[:, 1:].max(1) / (amp.sum(1) + 1e-12)               # k>=2 peak share
    mu = res.mean(1, keepdims=True)
    std = res.std(1) + 1e-12
    a = np.abs(res)
    amax = a.max(1)
    amax2 = -np.partition(-a, 1, axis=1)[:, 1]
    t = np.arange(1, d)
    cs = np.cumsum(res, axis=1)
    left = cs[:, t - 1] / t
    right = (cs[:, -1:] - cs[:, t - 1]) / (d - t)
    shift = np.abs(left - right).max(1)
    d1 = np.abs(np.diff(v, axis=1)).max(1)
    rstd = v.std(1) + 1e-12
    r1 = (res[:, 1:] * res[:, :-1]).mean(1) / (std ** 2)
    kurt = (res ** 4).mean(1) / (std ** 4)
    energy = (res ** 2).sum(1) / (((v - v.mean(1, keepdims=True)) ** 2).sum(1) + 1e-12)
    return np.stack([std, amax / std, amax2 / std, shift / std, spec,
                     d1 / rstd, r1, kurt, energy], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    assert d == 64
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    F = features(X)
    mu = F.mean(0)
    sd = F.std(0) + 1e-12
    Z = ((F - mu) / sd).astype(np.float32)
    n = len(Z)
    rng = np.random.default_rng(SEED)
    W = np.zeros((NF, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    sw = np.where(y == 1, WPOS, 1.0).astype(np.float32)
    swsum = sw.sum()
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            z, yy, w = Z[idx], y[idx], sw[idx]
            S = z @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S); P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            P *= (w / swsum)[:, None]
            gW = (z.T @ P).astype(np.float32) + L2 * W
            gb = P.sum(0).astype(np.float32)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<3i", MAGIC, NF, d)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W[:, 1].astype("<f4").tobytes() + np.float32(0.0).astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* Harmonic-residual detector: ./infer weights.bin in.rec N
 * Fits a 3-harmonic sinusoid to each 64-sample window (Cholesky on fixed normal equations),
 * computes the same nine residual features as train.py, and thresholds a stored linear head.
 * Weights: int32 magic 0x53524531, int32 NF, int32 d, float32 mu[NF], sd[NF], W[NF], b. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#ifndef M_PI
#define M_PI 3.14159265358979323846
#endif

#define ND 64
#define NH 3
#define NC (1 + 2 * NH)
#define NKK 10
#define NF 9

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

static double Dm[ND][NC], ch[NC][NC];

static void build_basis(void) {
    double XtX[NC][NC];
    for (int i = 0; i < ND; i++) {
        Dm[i][0] = 1.0;
        for (int k = 1; k <= NH; k++) {
            Dm[i][2 * k - 1] = cos(2.0 * M_PI * k * i / ND);
            Dm[i][2 * k]     = sin(2.0 * M_PI * k * i / ND);
        }
    }
    for (int a = 0; a < NC; a++)
        for (int b = 0; b < NC; b++) {
            double s = 0;
            for (int i = 0; i < ND; i++) s += Dm[i][a] * Dm[i][b];
            XtX[a][b] = s;
        }
    for (int a = 0; a < NC; a++)
        for (int b = 0; b <= a; b++) {
            double s = XtX[a][b];
            for (int m = 0; m < b; m++) s -= ch[a][m] * ch[b][m];
            if (a == b) ch[a][b] = sqrt(s);
            else        ch[a][b] = s / ch[b][b];
        }
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 12) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, nfh, d;
    memcpy(&magic, wb, 4); memcpy(&nfh, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (magic != 0x53524531 || nfh != NF || d != ND ||
        nw != 12 + 4L * (3 * NF + 1)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *mu = (const float *)(wb + 12);
    const float *sd = mu + NF, *W = sd + NF;
    float bias; memcpy(&bias, W + NF, 4);
    build_basis();
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double cosT[NKK][ND], sinT[NKK][ND];
    for (int k = 0; k < NKK; k++)
        for (int i = 0; i < ND; i++) {
            cosT[k][i] = cos(2.0 * M_PI * (k + 1) * i / ND);
            sinT[k][i] = sin(2.0 * M_PI * (k + 1) * i / ND);
        }
    double res[ND], v[ND];
    for (long it = 0; it < N; it++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", it, k, d); return 3; }
        for (int i = 0; i < ND; i++) v[i] = xi[i] / 255.0 * 8.0 - 4.0;
        double rhs[NC], beta[NC];
        for (int a = 0; a < NC; a++) {
            double s = 0;
            for (int i = 0; i < ND; i++) s += Dm[i][a] * v[i];
            rhs[a] = s;
        }
        for (int a = 0; a < NC; a++) {                       /* forward solve L z = rhs */
            double s = rhs[a];
            for (int m = 0; m < a; m++) s -= ch[a][m] * beta[m];
            beta[a] = s / ch[a][a];
        }
        for (int a = NC - 1; a >= 0; a--) {                  /* back solve L^T beta = z */
            double s = beta[a];
            for (int m = a + 1; m < NC; m++) s -= ch[m][a] * beta[m];
            beta[a] = s / ch[a][a];
        }
        for (int i = 0; i < ND; i++) {
            double s = 0;
            for (int a = 0; a < NC; a++) s += Dm[i][a] * beta[a];
            res[i] = v[i] - s;
        }
        double rmu = 0;
        for (int i = 0; i < ND; i++) rmu += res[i];
        rmu /= ND;
        double rstd = 0, amax = 0, amax2 = 0, m4 = 0, e2 = 0;
        double vmu = 0, vstd = 0, d1max = 0, r1 = 0;
        for (int i = 0; i < ND; i++) { vmu += v[i]; rstd += (res[i] - rmu) * (res[i] - rmu); m4 += res[i] * res[i] * res[i] * res[i]; e2 += res[i] * res[i]; }
        vmu /= ND;
        for (int i = 0; i < ND; i++) vstd += (v[i] - vmu) * (v[i] - vmu);
        vstd = sqrt(vstd / ND) + 1e-12;
        for (int i = 0; i < ND; i++) {
            double a = fabs(res[i]);
            if (a > amax) { amax2 = amax; amax = a; } else if (a > amax2) amax2 = a;
            if (i > 0) {
                double dd = fabs(v[i] - v[i - 1]);
                if (dd > d1max) d1max = dd;
                r1 += res[i] * res[i - 1];
            }
        }
        rstd = sqrt(rstd / ND) + 1e-12;
        r1 = (r1 / (ND - 1)) / (rstd * rstd);
        double shift = 0, csum = 0, tot = 0;
        for (int i = 0; i < ND; i++) tot += res[i];
        for (int t = 1; t < ND; t++) {
            csum += res[t - 1];
            double diff = fabs(csum / t - (tot - csum) / (ND - t));
            if (diff > shift) shift = diff;
        }
        double spec = 0, ssum = 0, smax = 0;
        for (int k = 0; k < NKK; k++) {
            double re = 0, im = 0;
            for (int i = 0; i < ND; i++) { re += res[i] * cosT[k][i]; im += res[i] * sinT[k][i]; }
            double amp = sqrt(re * re + im * im);
            ssum += amp;
            if (k > 0 && amp > smax) smax = amp;
        }
        spec = smax / (ssum + 1e-12);
        double f[NF];
        f[0] = rstd; f[1] = amax / rstd; f[2] = amax2 / rstd; f[3] = shift / rstd;
        f[4] = spec; f[5] = d1max / vstd; f[6] = r1;
        f[7] = (m4 / ND) / (rstd * rstd * rstd * rstd);
        f[8] = e2 / (((v[0] - vmu) * (v[0] - vmu)) * 0 + (e2 >= 0 ? 1 : 1)); /* placeholder replaced below */
        /* energy fraction: sum res^2 / sum (v - vmu)^2 */
        double vss = 0;
        for (int i = 0; i < ND; i++) vss += (v[i] - vmu) * (v[i] - vmu);
        f[8] = e2 / (vss + 1e-12);
        double s = bias;
        for (int j = 0; j < NF; j++) s += W[j] * (float)((f[j] - mu[j]) / sd[j]);
        unsigned char out = s > 0.0f ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```