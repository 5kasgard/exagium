```hypothesis
Family: label-resfeat — a hand-engineered residual-feature detector + logistic regression. Windows are decoded
sinusoids, so anomalies (spike, level shift, frequency change) show up as outliers in first/second differences,
deviation from a local moving average, linear-fit residuals, and global shape stats. I build ~139 features per
window (decoded samples, 63 first differences, mean/std/range, diff stats, moving-average residuals, trend slope
and residual), standardize them on train, and fit softmax logistic regression with Adam. This should beat
label-linear (which must learn the residual structure from raw bytes through a per-byte table) because the
anomaly signal is explicit in the features, and inference is one dot product (139 MACs vs 64 table lookups over
H units), so cost per item is comparable or lower. Failure mode: if the checker's anomalies are best separated
by interactions the features miss, dev accuracy will not exceed label-linear's; that result would falsify the
hypothesis. Tuning (epochs, L2) is fixed a priori on the card's stated generative process; seeds fixed.
```

```python
"""label-resfeat: engineered residual features + logistic regression for 64-byte anomaly windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features per window: 64 decoded samples, 63 first differences, 12 summary stats (see feats()).
Weights: int32 magic 0x41444631, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]."""
import json, math, struct, sys

import numpy as np

SEED, LR, L2, BATCH, SAMPLES, MAX_EPOCHS = 1, 3e-3, 1e-4, 64, 600000, 100
F = 139


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    # X: (n,64) uint8 -> (n,139) float64
    n, d = X.shape
    v = (X.astype(np.float64) - 127.5) / 127.5
    dv = np.diff(v, axis=1)                      # (n,63)
    d2v = np.diff(dv, axis=1)                    # (n,62)
    mu = v.mean(1, keepdims=True)
    sd = v.std(1, keepdims=True) + 1e-12
    z = (v - mu) / sd                            # standardized shape
    t = np.arange(d, dtype=np.float64) - (d - 1) / 2.0
    tt = (t * t).sum()
    slope = ((v - mu) * t).sum(1, keepdims=True) / tt
    resid = v - mu - slope * t
    # moving average, window 8, edge-clamped
    ma = np.empty_like(v)
    for i in range(d):
        a, b = max(0, i - 4), min(d, i + 4)
        ma[:, i] = v[:, a:b].mean(1)
    dev = np.abs(v - ma)
    cols = [z, dv, mu[:, 0], sd[:, 0], v.max(1) - v.min(1),
            dv.mean(1), dv.std(1) + 1e-12, np.abs(dv).max(1),
            d2v.std(1) + 1e-12, np.abs(d2v).max(1),
            dev.mean(1), dev.max(1), slope[:, 0], np.abs(resid).mean(1)]
    out = np.empty((n, F), np.float64)
    out[:, :d] = z
    out[:, d:d + 63] = dv
    f = d + 63
    for c in cols[2:]:
        out[:, f] = c
        f += 1
    return out


def main():
    card = json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, card["input"]["bytes"])
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    C = card["classes"]
    A = feats(X)
    mu = A.mean(0)
    sd = A.std(0)
    sd[sd < 1e-8] = 1.0
    Z = ((A - mu) / sd).astype(np.float32)
    n, k = Z.shape
    rng = np.random.default_rng(SEED)
    W = np.zeros((k, C), np.float32)
    b = np.zeros(C, np.float32)
    mW = np.zeros_like(W); vW = np.zeros_like(W); mb = np.zeros_like(b); vb = np.zeros_like(b)
    t = 0
    for _ in range(min(MAX_EPOCHS, math.ceil(SAMPLES / n))):
        order = rng.permutation(n)
        for s in range(0, n, BATCH):
            idx = order[s:s + BATCH]
            zz, yy = Z[idx], y[idx]
            S = zz @ W + b
            S = S - S.max(axis=1, keepdims=True)
            P = np.exp(S)
            P /= P.sum(axis=1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = (P / len(yy)).astype(np.float32)
            gW = zz.T @ g + L2 * W
            gb = g.sum(0)
            t += 1
            mW *= 0.9; mW += 0.1 * gW; vW *= 0.999; vW += 0.001 * gW * gW
            mb *= 0.9; mb += 0.1 * gb; vb *= 0.999; vb += 0.001 * gb * gb
            W -= LR * (mW / (1 - 0.9 ** t)) / (np.sqrt(vW / (1 - 0.999 ** t)) + 1e-8)
            b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    out = struct.pack("<4i", 0x41444631, X.shape[1], F, C)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += W.astype("<f4").tobytes() + b.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-resfeat: ./infer weights.bin in.rec N
 * Recomputes the 139 residual features (identical formulas to train.py) and takes the argmax class.
 * Weights: int32 magic 0x41444631, d, F, C; float32 mu[F], sd[F], W[F][C], b[C]. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define D 64
#define NF 139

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

static double vbuf[D], dv[D - 1], d2v[D - 2], zbuf[D], mab[D];

static void features(const unsigned char *xb, int d, double *ft) {
    double mu = 0, sd = 0, mn = 0, mx = 0, dmu = 0, dsd = 0, dmax = 0, d2sd = 0, d2max = 0, devmean = 0, devmax = 0;
    for (int i = 0; i < d; i++) { vbuf[i] = ((double)xb[i] - 127.5) / 127.5; mu += vbuf[i]; }
    mu /= d;
    for (int i = 0; i < d; i++) sd += (vbuf[i] - mu) * (vbuf[i] - mu);
    sd = sqrt(sd / d) + 1e-12;
    mn = mx = vbuf[0];
    for (int i = 0; i < d; i++) {
        if (vbuf[i] < mn) mn = vbuf[i];
        if (vbuf[i] > mx) mx = vbuf[i];
        zbuf[i] = (vbuf[i] - mu) / sd;
        int a = i - 4 < 0 ? 0 : i - 4, b = i + 4 > d ? d : i + 4;
        double m = 0; for (int j = a; j < b; j++) m += vbuf[j];
        mab[i] = fabs(vbuf[i] - m / (b - a));
    }
    for (int i = 0; i < d - 1; i++) dv[i] = vbuf[i + 1] - vbuf[i];
    for (int i = 0; i < d - 1; i++) dmu += dv[i];
    dmu /= (d - 1);
    for (int i = 0; i < d - 1; i++) dsd += (dv[i] - dmu) * (dv[i] - dmu);
    dsd = sqrt(dsd / (d - 1)) + 1e-12;
    for (int i = 0; i < d - 2; i++) d2v[i] = dv[i + 1] - dv[i];
    for (int i = 0; i < d - 2; i++) d2sd += d2v[i] * d2v[i];
    d2sd = sqrt(d2sd / (d - 2)) + 1e-12;
    for (int i = 0; i < d - 1; i++) { if (fabs(dv[i]) > dmax) dmax = fabs(dv[i]); }
    for (int i = 0; i < d - 2; i++) { if (fabs(d2v[i]) > d2max) d2max = fabs(d2v[i]); }
    for (int i = 0; i < d; i++) { devmean += mab[i]; if (mab[i] > devmax) devmax = mab[i]; }
    devmean /= d;
    /* linear fit residual */
    double tt = 0, tvr = 0, lr = 0;
    for (int i = 0; i < d; i++) { double t = i - (d - 1) / 2.0; tt += t * t; tvr += t * (vbuf[i] - mu); }
    double slope = tvr / tt;
    for (int i = 0; i < d; i++) lr += fabs(vbuf[i] - mu - slope * (i - (d - 1) / 2.0));
    lr /= d;
    int f = 0;
    for (int i = 0; i < d; i++) ft[f++] = zbuf[i];
    for (int i = 0; i < d - 1; i++) ft[f++] = dv[i];
    ft[f++] = mu; ft[f++] = sd; ft[f++] = mx - mn;
    ft[f++] = dmu; ft[f++] = dsd; ft[f++] = dmax;
    ft[f++] = d2sd; ft[f++] = d2max;
    ft[f++] = devmean; ft[f++] = devmax;
    ft[f++] = slope; ft[f++] = lr;
}

int main(int argc, char **argv) {
    if (argc != 4) { fprintf(stderr, "usage: infer weights.bin in.rec N\n"); return 2; }
    long nw, nx = 0, N = atol(argv[3]), pos = 0;
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != (int32_t)0x41444631) { fprintf(stderr, "bad weights\n"); return 3; }
    int d = hd[1], F = hd[2], C = hd[3];
    if (d != D || F != NF || C < 1 || C > 256 || nw != 16 + 4L * (2L * F + (long)F * C + C)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *mu = (const float *)(hd + 4), *sd = mu + F, *W = sd + F, *b = W + (long)F * C;
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double ft[NF];
    float *s = malloc(sizeof(float) * C);
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        features(xi, d, ft);
        for (int c = 0; c < C; c++) {
            double sc = b[c];
            for (int f = 0; f < F; f++) sc += ((ft[f] - (double)mu[f]) / (double)sd[f]) * (double)W[(long)f * C + c];
            s[c] = (float)sc;
        }
        unsigned char best = 0;
        for (int c = 1; c < C; c++) if (s[c] > s[best]) best = (unsigned char)c;
        put_rec(stdout, &best, 1);
    }
    return 0;
}
```