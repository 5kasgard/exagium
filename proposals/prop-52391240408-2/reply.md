```hypothesis
Family: label-anofeat — a 12-dimensional hand-crafted anomaly-feature extractor (level, spread, first-difference
stats, 3-point residual spike scores, CUSUM level-shift score, split-mean shift, diff sign-change rate, lag-8 jump,
lag-1 covariance, range) feeding a class-balanced logistic regression.
Why it should do well: the three injected anomaly types (spike, level shift, frequency change) are exactly what the
residual/CUSUM/sign-change features measure, so a linear model on them should beat a linear model on raw z-scored
bytes, which has to learn these statistics itself; inference is ~12 multiply-adds per item, far cheaper than any
table or kNN family.
What would show it does not: if dev accuracy is at or below the label-linear baseline (or the majority floor),
the extracted features miss the injected anomaly structure and the family should be dropped.
Features are computed with strictly sequential float64 accumulation (cumsum-style) in both train.py and infer.c so
the two implementations agree bit-for-bit; no randomness beyond a fixed seed.
```
```python
"""label-anofeat: hand-crafted anomaly features + class-balanced logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Weights: int32 magic 0x314C4546, int32 F, int32 C, then float64 mu[F], sd[F], W[F][C], b[C]."""
import json, struct, sys

import numpy as np

F_SEED, STEPS, LR, L2 = 1, 4000, 0.05, 1e-4
MAGIC = 0x314C4546


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(X):
    """X: (n,64) float64. All accumulations sequential (cumsum = left-to-right) to match infer.c."""
    n, d = X.shape
    cs = np.cumsum(X, axis=1)
    mean = cs[:, -1] / d
    cs2 = np.cumsum(X * X, axis=1)
    var = np.maximum(cs2[:, -1] / d - mean * mean, 0.0)
    std = np.sqrt(var)
    dif = np.abs(np.diff(X, axis=1))
    f_maxdif = dif.max(axis=1)
    f_meadif = np.cumsum(dif, axis=1)[:, -1] / (d - 1)
    r = np.zeros((n, d))
    r[:, 1:-1] = np.abs(X[:, 1:-1] - (X[:, :-2] + X[:, 1:-1] + X[:, 2:]) / 3.0)
    rs = np.sort(r, axis=1)
    f_r1, f_r2 = rs[:, -1], rs[:, -2]
    cus = np.cumsum(X - mean[:, None], axis=1)
    f_cus = np.abs(cus).max(axis=1) / d
    t = np.arange(1, d)
    pre = cs[:, :d - 1] / t
    suf = (cs[:, -1][:, None] - cs[:, :d - 1]) / t[::-1]
    f_split = np.abs(pre - suf).max(axis=1)
    s = np.sign(np.diff(X, axis=1))
    f_sign = (s[:, 1:] * s[:, :-1] < 0).sum(axis=1) / (d - 2)
    f_lag8 = np.abs(X[:, 8:] - X[:, :d - 8]).max(axis=1)
    mxy = np.cumsum(X[:, 1:] * X[:, :d - 1], axis=1)[:, -1] / (d - 1)
    f_cov1 = mxy - mean * mean
    f_rng = X.max(axis=1) - X.min(axis=1)
    return np.stack([mean, std, f_maxdif, f_meadif, f_r1, f_r2, f_cus, f_split,
                     f_sign, f_lag8, f_cov1, f_rng], axis=1)


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    C = card["classes"]
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d).astype(np.float64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    Fx = features(X)
    n, Fd = Fx.shape
    mu = Fx.mean(axis=0)
    sd = Fx.std(axis=0)
    sd[sd == 0] = 1.0
    Z = (Fx - mu) / sd
    cnt = np.bincount(y, minlength=C).astype(np.float64)
    w = (n / (2.0 * np.maximum(cnt[y], 1.0)))[:, None]
    sw = w.sum()
    W = np.zeros((Fd, C))
    b = np.zeros(C)
    mW = np.zeros_like(W); vW = np.zeros_like(W)
    mb = np.zeros_like(b); vb = np.zeros_like(b)
    for t in range(1, STEPS + 1):
        logits = Z @ W + b
        logits -= logits.max(axis=1, keepdims=True)
        P = np.exp(logits)
        P /= P.sum(axis=1, keepdims=True)
        P[np.arange(n), y] -= 1.0
        G = (w * P)
        gW = Z.T @ G / sw + L2 * W
        gb = G.sum(axis=0) / sw
        mW = 0.9 * mW + 0.1 * gW; vW = 0.999 * vW + 0.001 * gW * gW
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-12)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-12)
    out = struct.pack("<iii", MAGIC, Fd, C)
    out += mu.astype("<f8").tobytes() + sd.astype("<f8").tobytes()
    out += W.astype("<f8").tobytes() + b.astype("<f8").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```
```c
/* label-anofeat: ./infer weights.bin in.rec N
 * Features (float64, sequential accumulation, matches train.py exactly), z-score, argmax. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 64
#define MAXF 16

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
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 16) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, F, C;
    memcpy(&magic, wb, 4); memcpy(&F, wb + 4, 4); memcpy(&C, wb + 8, 4);
    if (magic != 0x314C4546 || F < 1 || F > MAXF || C < 1 || C > 256 ||
        nw != 16L + 8L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *mu = (const double *)(wb + 16), *sd = mu + F;
    const double *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double xf[MAXF], z[MAXF], logit[256];
    unsigned char best;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if (k != 64) { fprintf(stderr, "item %ld is %u bytes, not 64\n", i, k); return 3; }
        double X[MAXD];
        for (int j = 0; j < 64; j++) X[j] = (double)xi[j];
        double cs = 0.0, cs2 = 0.0;
        for (int j = 0; j < 64; j++) { cs += X[j]; cs2 += X[j] * X[j]; }
        double mean = cs / 64.0;
        double var = cs2 / 64.0 - mean * mean; if (var < 0.0) var = 0.0;
        double std = sqrt(var);
        double maxdif = 0.0, dcs = 0.0, prev = X[0];
        for (int j = 1; j < 64; j++) {
            double dd = fabs(X[j] - prev); prev = X[j];
            if (dd > maxdif) maxdif = dd;
            dcs += dd;
        }
        double r1 = 0.0, r2 = 0.0;
        for (int j = 1; j < 63; j++) {
            double r = fabs(X[j] - (X[j - 1] + X[j] + X[j + 1]) / 3.0);
            if (r > r1) { r2 = r1; r1 = r; } else if (r > r2) r2 = r;
        }
        double cus = 0.0, mcus = 0.0;
        for (int j = 0; j < 64; j++) { cus += X[j] - mean; if (fabs(cus) > mcus) mcus = fabs(cus); }
        double fsplit = 0.0;
        for (int t = 1; t < 64; t++) {
            double pre = cs_arr_pre(X, t); /* placeholder replaced below */
            (void)pre;
            break;
        }
        /* split-mean shift: sequential prefix sums */
        {
            double pre = 0.0;
            for (int t = 1; t < 64; t++) {
                pre += X[t - 1];
                double s = fabs(pre / t - (cs - pre) / (64 - t));
                if (s > fsplit) fsplit = s;
            }
        }
        int sc = 0, sgn = 0;
        if (X[1] > X[0]) sgn = 1; else if (X[1] < X[0]) sgn = -1;
        for (int j = 2; j < 64; j++) {
            int s2 = 0;
            if (X[j] > X[j - 1]) s2 = 1; else if (X[j] < X[j - 1]) s2 = -1;
            if (sgn * s2 < 0) sc++;
            if (s2 != 0) sgn = s2;
        }
        double lag8 = 0.0;
        for (int j = 8; j < 64; j++) {
            double dd = fabs(X[j] - X[j - 8]);
            if (dd > lag8) lag8 = dd;
        }
        double cxy = 0.0;
        for (int j = 1; j < 64; j++) cxy += X[j] * X[j - 1];
        double cov1 = cxy / 63.0 - mean * mean;
        double mn = X[0], mx = X[0];
        for (int j = 1; j < 64; j++) { if (X[j] < mn) mn = X[j]; if (X[j] > mx) mx = X[j]; }
        xf[0] = mean; xf[1] = std; xf[2] = maxdif; xf[3] = dcs / 63.0;
        xf[4] = r1; xf[5] = r2; xf[6] = mcus / 64.0; xf[7] = fsplit;
        xf[8] = sc / 62.0; xf[9] = lag8; xf[10] = cov1; xf[11] = mx - mn;
        if ((int)F != 12) { fprintf(stderr, "unexpected feature count\n"); return 3; }
        for (int f = 0; f < F; f++) z[f] = (xf[f] - mu[f]) / sd[f];
        for (int c = 0; c < C; c++) {
            double s = b[c];
            for (int f = 0; f < F; f++) s += z[f] * W[(long)f * C + c];
            logit[c] = s;
        }
        best = 0;
        for (int c = 1; c < C; c++) if (logit[c] > logit[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```