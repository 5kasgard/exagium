```hypothesis
Family: "anofeat-logreg" — hand-crafted anomaly features + L2 logistic regression.
Windows are 64-byte noisy sinusoids; the three injected anomaly types (spike, level shift,
frequency change) are exactly what simple window statistics expose: extreme z-scored residuals
(spike), first/second-half mean gap (shift), half std log-ratio and lag-1 autocorrelation /
zero-crossing counts (frequency change), plus 8-segment residual profiles. 32 features,
full-batch Adam logistic regression, deterministic. Class weight and score threshold are tuned
only on the card's tuning split (last 20% of train.in by file order), then refit on all of train.
Inference is one pass of ~30 double-precision accumulations per item, so cost should be a few
thousand instructions/item — far below feat-mlp's 493k — with accuracy near the 0.9815 anofeat /
0.9810 spec front. If tuned dev accuracy stays at or below label-linear's level (or below the
0.895 majority floor behaviour), the feature set is not capturing the injections and the family fails.
```

```python
"""anofeat-logreg: hand-crafted anomaly features + logistic regression for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic, seed 1, single thread)
Features (computed identically in infer.c): window mean/sd, z-scored residual stats (min, max,
mean|r|, max|r|, counts |r|>2/3/4), |diff| stats, first/second-half mean gap, half std log-ratio,
lag-1 autocorrelation, zero-crossing counts per half, and per-8-sample-segment max/mean |r| (16).
Full-batch Adam logistic regression, L2 1e-3, 2000 iters. Class weight w1 and decision threshold
tuned ONLY on the tuning split (last 20% of train.in rows by file order), then refit on all train.
Weights file: int32 magic 0x41464531, NF, d, 0; float32 fmu[NF], fsd[NF], w[NF], b."""
import json, math, struct, sys

import numpy as np

SEED, ITERS, LR, L2, D, NF = 1, 2000, 0.05, 1e-3, 64, 32
MAGIC = 0x41464531
W1_GRID = [1.0, 2.0, 3.0, 4.0, 6.0, 8.0, 12.0]


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    v = X.astype(np.float64) * (8.0 / 255.0) - 4.0
    mu = v.mean(1, keepdims=True)
    sd = np.maximum(v.std(1, keepdims=True), 1e-6)
    r = (v - mu) / sd
    d = np.diff(r, axis=1)
    h1, h2 = r[:, :32], r[:, 32:]
    sd1, sd2 = h1.std(1), h2.std(1)
    zc = (r[:, :-1] * r[:, 1:]) < 0
    cols = [v.mean(1), sd[:, 0], r.min(1), r.max(1), np.abs(r).mean(1), np.abs(r).max(1),
            (np.abs(r) > 2).sum(1).astype(np.float64), (np.abs(r) > 3).sum(1).astype(np.float64),
            (np.abs(r) > 4).sum(1).astype(np.float64), np.abs(d).max(1), np.abs(d).mean(1),
            np.abs(h1.mean(1) - h2.mean(1)), np.log((sd1 + 1e-6) / (sd2 + 1e-6)),
            (r[:, :-1] * r[:, 1:]).mean(1), zc[:, :31].sum(1).astype(np.float64),
            zc[:, 32:].sum(1).astype(np.float64)]
    for s in range(8):
        rs = r[:, s * 8:(s + 1) * 8]
        cols += [np.abs(rs).max(1), np.abs(rs).mean(1)]
    return np.stack(cols, axis=1)


def fit(Zn, y, w1):
    n, f = Zn.shape
    w = np.zeros(f)
    b = 0.0
    mw = np.zeros(f); vw = np.zeros(f); mb = vb = 0.0
    sw = np.where(y == 1, w1, 1.0)
    for t in range(1, ITERS + 1):
        p = 1.0 / (1.0 + np.exp(-(Zn @ w + b)))
        e = (p - y) * sw
        gw = Zn.T @ e / n + L2 * w
        gb = e.sum() / n
        mw = 0.9 * mw + 0.1 * gw; vw = 0.999 * vw + 0.001 * gw * gw
        mb = 0.9 * mb + 0.1 * gb; vb = 0.999 * vb + 0.001 * gb * gb
        w -= LR * (mw / (1 - 0.9 ** t)) / (np.sqrt(vw / (1 - 0.999 ** t)) + 1e-8)
        b -= LR * (mb / (1 - 0.9 ** t)) / (np.sqrt(vb / (1 - 0.999 ** t)) + 1e-8)
    return w, b


def best_threshold(scores, y):
    cand = np.unique(scores)
    ths = [cand[0] - 1e-9]
    ths += [(cand[i] + cand[i + 1]) / 2.0 for i in range(len(cand) - 1)]
    ths.append(cand[-1] + 1e-9)
    best_t, best_acc = 0.0, -1.0
    for t in ths:
        acc = ((scores > t).astype(np.int64) == y).mean()
        if acc > best_acc:
            best_acc, best_t = acc, t
    return best_t, best_acc


def main():
    json.load(open(sys.argv[1]))
    X = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, D)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    n = len(y)
    n_tune = n - n // 5  # last 20% of rows (file order) is the tuning split
    F = feats(X)

    # --- tuning phase: features normalised on the tuning-train subset only ---
    Ft = F[:n_tune]
    mu_t, sd_t = Ft.mean(0), np.maximum(Ft.std(0), 1e-9)
    Zt = (Ft - mu_t) / sd_t
    yt = y[:n_tune]
    Ze = (F[n_tune:] - mu_t) / sd_t
    ye = y[n_tune:]
    best = (-1.0, W1_GRID[0], 0.0)
    for w1 in W1_GRID:
        w, b = fit(Zt, yt, w1)
        t, acc = best_threshold(Zt @ w + b, yt)  # threshold chosen on tuning-train scores
        acc_e = ((Ze @ w + b > t).astype(np.int64) == ye).mean()
        if acc_e > best[0]:
            best = (acc_e, w1, t)
    _, w1, thr = best

    # --- final fit on all training rows ---
    mu, sd = F.mean(0), np.maximum(F.std(0), 1e-9)
    Z = (F - mu) / sd
    w, b = fit(Z, y, w1)
    b -= thr  # fold tuned threshold into the bias

    out = struct.pack("<4i", MAGIC, NF, D, 0)
    out += mu.astype("<f4").tobytes() + sd.astype("<f4").tobytes()
    out += w.astype("<f4").tobytes() + struct.pack("<f", b)
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* anofeat-logreg: ./infer weights.bin in.rec N
 * Recomputes the 32 anomaly features (identically to train.py), normalises with stored
 * feature mean/sd, scores with a linear model; output byte = 1 if score > 0 else 0.
 * Weights: int32 magic 0x41464531, NF, d, 0; float32 fmu[NF], fsd[NF], w[NF], b. */
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define NF 32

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
    int32_t *hd = (int32_t *)slurp(argv[1], &nw);
    if (nw < 16 || hd[0] != 0x41464531) { fprintf(stderr, "bad weights\n"); return 3; }
    int nf = hd[1], d = hd[2];
    if (nf != NF || d < 1 || d > 65536 || nw != 16L + 4L * (3 * nf + 1)) {
        fprintf(stderr, "bad weights size\n"); return 3;
    }
    const float *fmu = (const float *)(hd + 4), *fsd = fmu + nf, *w = fsd + nf;
    float bias = w[nf];

    unsigned char *x = N ? slurp(argv[2], &nx) : NULL;
    double v[64], r[64];
    for (long i = 0; i < N; i++) {
        uint32_t k; const unsigned char *xi = next_rec(x, nx, &pos, &k);
        if ((int)k != d) { fprintf(stderr, "item %ld is %u bytes, not %d\n", i, k, d); return 3; }
        double mu = 0.0, sd = 0.0;
        for (int j = 0; j < d; j++) { v[j] = xi[j] * (8.0 / 255.0) - 4.0; mu += v[j]; }
        mu /= d;
        for (int j = 0; j < d; j++) { double t = v[j] - mu; sd += t * t; }
        sd = sqrt(sd / d); if (sd < 1e-6) sd = 1e-6;
        for (int j = 0; j < d; j++) r[j] = (v[j] - mu) / sd;

        double f[NF];
        double minr = r[0], maxr = r[0], mabs = 0.0, mxabs = fabs(r[0]), c2 = 0, c3 = 0, c4 = 0;
        double mxd = 0.0, mad = 0.0, ac1 = 0.0, h1m = 0.0, h2m = 0.0, h1s = 0.0, h2s = 0.0;
        double zc1 = 0.0, zc2 = 0.0;
        int half = d / 2;
        for (int j = 0; j < d; j++) {
            double a = fabs(r[j]);
            if (r[j] < minr) minr = r[j];
            if (r[j] > maxr) maxr = r[j];
            mabs += a; if (a > mxabs) mxabs = a;
            if (a > 2) c2 += 1; if (a > 3) c3 += 1; if (a > 4) c4 += 1;
            if (j < d - 1) {
                double dd = fabs(r[j + 1] - r[j]);
                if (dd > mxd) mxd = dd; mad += dd;
                ac1 += r[j] * r[j + 1];
                if (r[j] * r[j + 1] < 0) { if (j < half - 1) zc1 += 1; else if (j >= half) zc2 += 1; }
            }
            if (j < half) { h1m += r[j]; h1s += r[j] * r[j]; }
            else { h2m += r[j]; h2s += r[j] * r[j]; }
        }
        mabs /= d; mad /= (d - 1); ac1 /= (d - 1);
        h1m /= half; h2m /= (d - half);
        h1s = sqrt(h1s / half - h1m * h1m); h2s = sqrt(h2s / (d - half) - h2m * h2m);

        f[0] = mu; f[1] = sd; f[2] = minr; f[3] = maxr; f[4] = mabs; f[5] = mxabs;
        f[6] = c2; f[7] = c3; f[8] = c4; f[9] = mxd; f[10] = mad;
        f[11] = fabs(h1m - h2m); f[12] = log((h1s + 1e-6) / (h2s + 1e-6)); f[13] = ac1;
        f[14] = zc1; f[15] = zc2;
        int seg = d / 8;
        for (int sidx = 0; sidx < 8; sidx++) {
            double smx = 0.0, sm = 0.0;
            for (int j = sidx * seg; j < (sidx + 1) * seg; j++) {
                double a = fabs(r[j]); sm += a; if (a > smx) smx = a;
            }
            f[16 + 2 * sidx] = smx; f[17 + 2 * sidx] = sm / seg;
        }

        double s = (double)bias;
        for (int q = 0; q < NF; q++) s += (double)w[q] * (f[q] - (double)fmu[q]) / (double)fsd[q];
        unsigned char out = s > 0.0 ? 1 : 0;
        put_rec(stdout, &out, 1);
    }
    return 0;
}
```