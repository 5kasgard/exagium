```hypothesis
Family: label-anofeat — a hand-crafted anomaly-feature linear model. Instead of learning per-byte tables
(label-linear), we compute 10 interpretable window statistics that directly match the three injected anomaly
types: global/half-window means and stds (level shift), max z-scored residual (spike), slope, half-window
diff-energy ratio and lag-1/lag-2 autocorrelation (frequency change). A deterministic full-batch logistic
regression (zero init, Adam, no RNG) is fit on these features; the decision threshold is tuned on the card's
tuning split (last 20% of train.in) to maximise accuracy under the 10% class imbalance, then the model is
refit on all of train. Weights.bin stores feature standardisation stats, the linear weights and the tuned
logit threshold; infer.c recomputes the features in C (double precision) and thresholds the score — so both
training and inference cost a few hundred flops per item, far below any table lookup over 64 bytes x classes.
Why it should win: the anomalies are injected parametric corruptions, so matched statistics beat generic
per-byte linear tables that cannot express max/segment-difference operators. A dev accuracy at or below
label-linear would show the hand-crafted features miss the corruption modes.
```

```python
"""label-anofeat: hand-crafted anomaly features + deterministic logistic regression.
python3 -s -P train.py card.json train.in train.key weights.bin   (no RNG: fully deterministic)
Features per d-byte window (decoded x = b*8/255 - 4): sd, max|z|, half-mean shifts, slope, half stds,
log diff-energy ratio, lag-1/lag-2 autocorrelation. Weights.bin: int32 magic 0x414E4F31, int32 F, int32 d,
then float64 fmu[F], fsd[F], w[F], b, logit(threshold). Threshold tuned on the tuning split (last 20%)."""
import json, struct, sys

import numpy as np

MAGIC = 0x414E4F31  # "ANOA"
ITERS, LR, L2 = 3000, 0.05, 1e-4


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(Xd):
    n, d = Xd.shape
    x = Xd * (8.0 / 255.0) - 4.0
    mu = x.mean(1, keepdims=True)
    xc = x - mu
    sd = np.sqrt((xc * xc).mean(1)) + 1e-9
    t = np.arange(d) - (d - 1) / 2.0
    slope = (xc * t).sum(1) / (t * t).sum()
    h = d // 2
    m1 = x[:, :h].mean(1)
    m2 = x[:, h:].mean(1)
    s1 = x[:, :h].std(1)
    s2 = x[:, h:].std(1)
    dd = np.diff(x, axis=1)
    hh = (d - 1) // 2
    de1 = (dd[:, :hh] ** 2).mean(1) + 1e-9
    de2 = (dd[:, hh:] ** 2).mean(1) + 1e-9
    lag1 = (xc[:, :-1] * xc[:, 1:]).mean(1) / (sd * sd)
    lag2 = (xc[:, :-2] * xc[:, 2:]).mean(1) / (sd * sd)
    zmax = np.abs(xc).max(1) / sd
    return np.column_stack([sd, zmax, (m1 - mu[:, 0]) / sd, (m2 - mu[:, 0]) / sd,
                            slope, s1, s2, np.log(de2 / de1), lag1, lag2])


def fit(Z, y, iters=ITERS, lr=LR, l2=L2):
    n, F = Z.shape
    w = np.zeros(F)
    b = 0.0
    mw = np.zeros(F)
    vw = np.zeros(F)
    mb = vb = 0.0
    for t in range(1, iters + 1):
        p = 1.0 / (1.0 + np.exp(-(Z @ w + b)))
        e = p - y
        gw = Z.T @ e / n + l2 * w
        gb = e.mean()
        mw = 0.9 * mw + 0.1 * gw
        vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb
        vb = 0.999 * vb + 0.001 * gb * gb
        w -= lr * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= lr * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, 64)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.float64)
    n, d = X.shape
    Fall = feats(X.astype(np.float64))
    fmu = Fall.mean(0)
    fsd = Fall.std(0) + 1e-9
    Z = (Fall - fmu) / fsd

    ntune = max(1, n // 5)
    w, b = fit(Z[:n - ntune], y[:n - ntune])
    sc = Z[n - ntune:] @ w + b
    order = np.argsort(sc)
    ss = sc[order]
    yy = y[n - ntune:][order]
    cands = np.concatenate([[-1e18], (ss[:-1] + ss[1:]) / 2.0, [1e18]])
    best, best_acc = 0.0, -1.0
    for c in cands:
        acc = ((sc >= c).astype(np.float64) == yy).mean()
        if acc > best_acc + 1e-12:
            best_acc, best = acc, c
    lt = float(np.log(best / (1.0 - best))) if 0.0 < best < 1.0 else (30.0 if best <= 0 else -30.0)

    w, b = fit(Z, y)
    out = struct.pack("<iii", MAGIC, Z.shape[1], d)
    out += fmu.astype("<f8").tobytes() + fsd.astype("<f8").tobytes()
    out += w.astype("<f8").tobytes() + struct.pack("<dd", float(b), lt)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anofeat: ./infer weights.bin in.rec N — recomputes anomaly features, thresholds a linear score.
 * Weights: int32 magic 0x414E4F31, int32 F, int32 d, then double fmu[F], fsd[F], w[F], b, lt. */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define MAXD 1024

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
    if (nw < 12 || memcmp(wb, "ANOA", 4) != 0) { fprintf(stderr, "bad weights\n"); return 3; }
    int32_t F, d;
    memcpy(&F, wb + 4, 4); memcpy(&d, wb + 8, 4);
    if (F < 1 || F > 256 || d < 8 || d > MAXD || nw != 12L + 8L * (3L * F + 2)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const double *fmu = (const double *)(wb + 12), *fsd = fmu + F, *W = fsd + F;
    double bias, lt;
    memcpy(&bias, W + F, 8); memcpy(&lt, W + F + 1, 8);
    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    unsigned char out1;
    double X[MAXD];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        for (int j = 0; j < d; j++) X[j] = xi[j] * (8.0 / 255.0) - 4.0;
        double mu = 0.0;
        for (int j = 0; j < d; j++) mu += X[j];
        mu /= d;
        double ss = 0.0, tt = 0.0, sl = 0.0, mx = 0.0;
        for (int j = 0; j < d; j++) {
            double c = X[j] - mu, t = j - (d - 1) / 2.0;
            ss += c * c; sl += c * t; tt += t * t;
            double a = fabs(c); if (a > mx) mx = a;
        }
        double sd = sqrt(ss / d) + 1e-9;
        int h = d / 2, hh = (d - 1) / 2;
        double m1 = 0, m2 = 0, v1 = 0, v2 = 0, de1 = 0, de2 = 0, l1 = 0, l2 = 0;
        for (int j = 0; j < d; j++) {
            if (j < h) m1 += X[j]; else m2 += X[j];
            if (j >= 1) l1 += (X[j - 1] - mu) * (X[j] - mu);
            if (j >= 2) l2 += (X[j - 2] - mu) * (X[j] - mu);
        }
        m1 /= h; m2 /= d - h;
        for (int j = 0; j < h; j++) { double c = X[j] - m1; v1 += c * c; }
        for (int j = h; j < d; j++) { double c = X[j] - m2; v2 += c * c; }
        v1 = sqrt(v1 / h); v2 = sqrt(v2 / (d - h));
        for (int j = 1; j <= hh; j++) de1 += (X[j] - X[j - 1]) * (X[j] - X[j - 1]);
        for (int j = hh + 1; j < d; j++) de2 += (X[j] - X[j - 1]) * (X[j] - X[j - 1]);
        de1 = de1 / hh + 1e-9; de2 = de2 / (d - 1 - hh) + 1e-9;
        double f[256];
        int c = 0;
        f[c++] = sd;
        f[c++] = mx / sd;
        f[c++] = (m1 - mu) / sd;
        f[c++] = (m2 - mu) / sd;
        f[c++] = sl / tt;
        f[c++] = v1;
        f[c++] = v2;
        f[c++] = log(de2 / de1);
        f[c++] = l1 / (d - 1) / (sd * sd);
        f[c++] = l2 / (d - 2) / (sd * sd);
        double sc = bias;
        for (int j = 0; j < F; j++) sc += W[j] * ((f[j] - fmu[j]) / fsd[j]);
        out1 = (sc >= lt) ? 1 : 0;
        put_rec(stdout, &out1, 1);
    }
    return 0;
}
```