```hypothesis
Family: feature-based anomaly detector ("anomaly-statfeats") — 16 hand-crafted time-series statistics per 64-byte
window (level, spread, max deviation, first/second differences, 16- and 8-sample level-shift contrasts, half-window
mean gap, linear-trend slope and max detrended residual, lag-1 autocorrelation overall and per half, high-freq energy
ratio), followed by a class-weighted L2 logistic regression trained with full-batch Adam in numpy.
Why: the three injected anomaly types (spike, level shift, frequency change) are each directly captured by one or
more of these statistics, so a 16-dim linear model on them should separate classes far better than 64 z-scored raw
byte tables (label-linear), at ~16 feature ops per item — much cheaper than any table lookup over 64*256 entries.
Failure mode: if injected anomalies are subtle relative to noise so that simple statistics do not separate them,
dev accuracy will fall to the majority floor (~0.895) and this family loses to label-linear; then hand-crafted
features are insufficient and learned per-position features are needed.
```

```python
"""anomaly-statfeats: hand-crafted time-series statistics + class-weighted logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features are computed from the decoded bytes (v = b*8/255 - 4); the model is linear in standardized features.
Threshold is tuned for accuracy on the tuning split (last 20% of train.in, file order), then the final model is
trained on all of train. Weights format: int32 magic 0x41464C31, int32 M(=16); float32 w[M], mu[M], sd[M], b, thr."""
import json, struct, sys

import numpy as np

MAGIC, NF, D, SEED = 0x41464C31, 16, 64, 1
ITERS, LR, L2 = 2000, 0.1, 1e-3


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def features(Xb):
    z = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    n = z.shape[0]
    cs = np.cumsum(z, axis=1)
    cs0 = np.concatenate([np.zeros((n, 1)), cs], axis=1)
    mean = cs[:, -1] / D
    ss = (z * z).sum(1)
    var = ss / D - mean * mean
    std = np.sqrt(np.maximum(var, 0.0))
    zc = z - mean[:, None]
    a2 = np.abs(zc).max(1)
    d1 = np.diff(z, axis=1)
    ad1 = np.abs(d1).max(1)
    mad1 = np.abs(d1).mean(1)
    d2 = np.diff(z, 2, axis=1)
    ad2 = np.abs(d2).max(1)
    idx = np.arange(16, D - 15)  # 16..48
    sh16 = np.abs((cs0[:, idx] - cs0[:, idx - 16]) / 16.0
                  - (cs0[:, idx + 16] - cs0[:, idx]) / 16.0).max(1)
    half = np.abs(cs0[:, 32] / 32.0 - (cs0[:, 64] - cs0[:, 32]) / 32.0)
    j = np.arange(8, D - 8)  # 8..55
    sh8 = np.abs((cs0[:, j] - cs0[:, j - 8]) / 8.0
                 - (cs0[:, j + 9] - cs0[:, j + 1]) / 8.0).max(1)
    t = np.arange(D) - (D - 1) / 2.0
    tt = (t * t).sum()
    slope = (zc * t).sum(1) / tt
    resid = zc - slope[:, None] * t
    mres = np.abs(resid).max(1)
    r1 = (z[:, :-1] * z[:, 1:]).sum(1) / (ss + 1e-12)
    sA = (z[:, :32] ** 2).sum(1)
    sB = (z[:, 32:] ** 2).sum(1)
    ra = (z[:, 0:31] * z[:, 1:32]).sum(1) / (sA + 1e-12)
    rb = (z[:, 32:63] * z[:, 33:64]).sum(1) / (sB + 1e-12)
    fr = np.abs(ra - rb)
    rng = z.max(1) - z.min(1)
    return np.stack([mean, std, a2, a2 / (std + 1e-3), ad1, ad1 / (std + 1e-3), ad2,
                     sh16, half, sh8, slope, mres, mad1, r1, fr, rng], axis=1)


def fit(F, y):
    mu = F.mean(0)
    sd = F.std(0)
    sd = np.where(sd < 1e-9, 1.0, sd)
    Z = (F - mu) / sd
    n = len(y)
    npos = max(int(y.sum()), 1)
    wp = np.ones(n)
    wp[y == 1] = (n - npos) / npos
    w = np.zeros(NF)
    b = 0.0
    mw, vw = np.zeros(NF), np.zeros(NF)
    mb = vb = 0.0
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-np.clip(Z @ w + b, -30.0, 30.0)))
        g = (p - y) * wp
        gw = (Z.T @ g) / n + L2 * w
        gb = g.mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b, mu, sd


def pick_threshold(s, y):
    o = np.argsort(s, kind="stable")
    ss, yy = s[o], y[o] == 1
    best_t, best_a = ss[-1] + 1.0, float((yy == 0).mean())
    for i in range(len(ss) - 1):
        thr = (ss[i] + ss[i + 1]) / 2.0
        acc = float(((ss >= thr) == yy).mean())
        if acc > best_a:
            best_a, best_t = acc, thr
    return best_t


def main():
    json.load(open(sys.argv[1]))  # card is read per contract
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    split = (n * 4) // 5
    Ftune = features(X[:split])
    w0, b0, mu0, sd0 = fit(Ftune, y[:split])
    s = ((Ftune - mu0) / sd0) @ w0 + b0
    thr = pick_threshold(s, y[:split])
    F = features(X)
    w, b, mu, sd = fit(F, y)
    sd = np.where(sd < 1e-9, 1.0, sd)
    out = struct.pack("<2i", MAGIC, NF)
    out += w.astype("<f4").tobytes() + mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += struct.pack("<2f", b, thr)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anomaly-statfeats: ./infer weights.bin in.rec N
 * Reads N records of 64 bytes each, computes 16 time-series statistics in double (mirroring train.py),
 * scores them with a stored linear model, and writes one output byte per record (1 = anomaly, else 0).
 * Weights: int32 magic 0x41464C31, int32 M(=16); float32 w[M], mu[M], sd[M], bias, threshold. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 16
#define DIM 64

static unsigned char *slurp(const char *p, long *n) {
    FILE *f = fopen(p, "rb");
    if (!f) { perror(p); exit(3); }
    fseek(f, 0, SEEK_END); *n = ftell(f); fseek(f, 0, SEEK_SET);
    unsigned char *b = malloc(*n ? *n : 1);
    if (!b) { fprintf(stderr, "oom\n"); exit(3); }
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

static void features(const unsigned char *xb, double *f) {
    double z[DIM], cs0[DIM + 1];
    cs0[0] = 0.0;
    for (int i = 0; i < DIM; i++) {
        z[i] = (double)xb[i] * (8.0 / 255.0) - 4.0;
        cs0[i + 1] = cs0[i] + z[i];
    }
    double mean = cs0[DIM] / DIM, ss = 0.0, mx = z[0], mn = z[0];
    for (int i = 0; i < DIM; i++) {
        ss += z[i] * z[i];
        if (z[i] > mx) mx = z[i];
        if (z[i] < mn) mn = z[i];
    }
    double var = ss / DIM - mean * mean;
    double sd = var > 0.0 ? sqrt(var) : 0.0;
    double a2 = 0.0, ad1 = 0.0, ad2 = 0.0, mad1 = 0.0;
    for (int i = 0; i < DIM; i++) {
        double a = fabs(z[i] - mean);
        if (a > a2) a2 = a;
    }
    for (int i = 0; i + 1 < DIM; i++) {
        double a = fabs(z[i + 1] - z[i]);
        if (a > ad1) ad1 = a;
        mad1 += a;
    }
    mad1 /= DIM - 1;
    for (int i = 0; i + 2 < DIM; i++) {
        double a = fabs(z[i + 2] - 2.0 * z[i + 1] + z[i]);
        if (a > ad2) ad2 = a;
    }
    double sh16 = 0.0;
    for (int i = 16; i <= 48; i++) {
        double la = (cs0[i] - cs0[i - 16]) / 16.0, rb = (cs0[i + 16] - cs0[i]) / 16.0;
        double a = fabs(la - rb);
        if (a > sh16) sh16 = a;
    }
    double half = fabs(cs0[32] / 32.0 - (cs0[64] - cs0[32]) / 32.0);
    double sh8 = 0.0;
    for (int i = 8; i <= 55; i++) {
        double la = (cs0[i] - cs0[i - 8]) / 8.0, rb = (cs0[i + 9] - cs0[i + 1]) / 8.0;
        double a = fabs(la - rb);
        if (a > sh8) sh8 = a;
    }
    double tt = 0.0, num = 0.0;
    for (int i = 0; i < DIM; i++) {
        double t = (double)i - (DIM - 1) / 2.0;
        tt += t * t;
        num += (z[i] - mean) * t;
    }
    double slope = num / tt;
    double mres = 0.0;
    for (int i = 0; i < DIM; i++) {
        double t = (double)i - (DIM - 1) / 2.0;
        double a = fabs((z[i] - mean) - slope * t);
        if (a > mres) mres = a;
    }
    double r1n = 0.0, san = 0.0, sbn = 0.0, sAd = 0.0, sBd = 0.0, ran = 0.0, rbn = 0.0;
    for (int i = 0; i + 1 < DIM; i++) r1n += z[i] * z[i + 1];
    for (int i = 0; i < 32; i++) sAd += z[i] * z[i];
    for (int i = 32; i < DIM; i++) sBd += z[i] * z[i];
    for (int i = 0; i < 31; i++) ran += z[i] * z[i + 1];
    for (int i = 32; i + 1 < DIM; i++) rbn += z[i] * z[i + 1];
    double r1 = r1n / (ss + 1e-12);
    double ra = ran / (sAd + 1e-12), rb = rbn / (sBd + 1e-12);
    f[0] = mean;             f[1] = sd;               f[2] = a2;
    f[3] = a2 / (sd + 1e-3); f[4] = ad1;              f[5] = ad1 / (sd + 1e-3);
    f[6] = ad2;              f[7] = sh16;             f[8] = half;
    f[9] = sh8;              f[10] = slope;           f[11] = mres;
    f[12] = mad1;            f[13] = r1;              f[14] = fabs(ra - rb);
    f[15] = mx - mn;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    unsigned char *wb = slurp(argv[1], &nw);
    if (nw < 8) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t magic, M;
    memcpy(&magic, wb, 4); memcpy(&M, wb + 4, 4);
    if (magic != 0x41464C31 || M != NF) { fprintf(stderr, "bad weights\n"); return 3; }
    if (nw != 8 + 4L * (3 * (long)M + 2)) { fprintf(stderr, "bad weights size\n"); return 3; }
    const float *w = (const float *)(wb + 8);
    const float *mu = w + M, *sd = mu + M;
    float bias, thr;
    memcpy(&bias, sd + M, 4);
    memcpy(&thr, sd + M + 1, 4);
    for (int i = 0; i < M; i++) if (!(sd[i] > 0.0f)) { fprintf(stderr, "bad weights\n"); return 3; }
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    for (long i = 0; i < N; i++) {
        uint32_t k;
        const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != DIM) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, DIM); return 3; }
        double f[NF], s = (double)bias;
        features(xi, f);
        for (int j = 0; j < NF; j++) s += (double)w[j] * (f[j] - (double)mu[j]) / (double)sd[j];
        unsigned char out = (s >= (double)thr) ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```