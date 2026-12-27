```hypothesis
Family: label-anommlp — a small MLP over 24 analytic per-window features computed from the 64 decoded
samples (mean/sd, deviation and difference stats, half-window mean/std shift, lag-1 autocorrelation per
half and their gap, linear-detrend residual peaks, a spike score |x_i - (x_{i-1}+x_{i+1})/2|, a best-split
level-shift score, first-half vs second-half spectral coherence at k=1..8 cycles/window, DFT peak location
and peak-to-second ratio, long-run length, extremes). Each of the three injected anomaly types maps onto a
dedicated feature (spike -> spike stat, level shift -> split stat, frequency change -> coherence/lag-1
drop/peak ratio), so a 24->24->2 MLP should separate them far better than raw-byte logistic regression
(label-linear, 0.9595). Inference is ~7k flops of table-free arithmetic per item, so cost should sit near
the linear family, well under anomfeat's 8789 ins/item. Risk: if the injected frequency changes are not
visible in half-window coherence, dev accuracy will stall near 0.96 and the family fails its goal.
Settings (epochs, hidden width, decision threshold for the 10% imbalance) are chosen only on the tuning
split (last 20% of train.in by file order), then the final model is retrained on all of train.
```

```python
"""label-anommlp: MLP over 24 analytic anomaly features for 64-byte windows.
python3 -s -P train.py card.json train.in train.key weights.bin   (deterministic: seed 1, single thread)
Features are computed identically in infer.c. Weight file: int32 magic 0x314D4641, D, H, C;
float32 mu[D], sd[D], W1[D*H] (feature-major), b1[H], W2[H*C], b2[C].
Hyperparameters and the decision threshold are tuned only on the tuning split (last 20% of train.in,
file order); the shipped weights are then retrained on all of train with the chosen threshold folded
into b2[1]."""
import json, math, struct, sys

import numpy as np

SEED, H, NC, D = 1, 24, 2, 24
LR, L2, BATCH, EPOCHS = 3e-3, 1e-4, 64, 80
MAGIC = 0x314D4641


def records(path):
    data, out, i = open(path, "rb").read(), [], 0
    while i < len(data):
        k = struct.unpack_from("<I", data, i)[0]
        out.append(data[i + 4:i + 4 + k])
        i += 4 + k
    return out


def feats(X):
    """X: (m, 64) float64 decoded samples. Returns (m, 24) feature matrix, matching infer.c."""
    n, h = 64, 32
    m = X.shape[0]
    i = np.arange(n)
    t = i - (n - 1) / 2.0
    tt = (t * t).sum()
    mean = X.mean(1)
    xc = X - mean[:, None]
    var = (xc * xc).mean(1)
    sd = np.sqrt(var)
    sdg = sd + 1e-9
    ax = np.abs(xc)
    d1 = X[:, 1:] - X[:, :-1]
    d2 = X[:, 2:] - X[:, :-2]
    m1 = X[:, :h].mean(1)
    m2 = X[:, h:].mean(1)
    v1 = ((X[:, :h] - m1[:, None]) ** 2).mean(1)
    v2 = ((X[:, h:] - m2[:, None]) ** 2).mean(1)
    sd1, sd2 = np.sqrt(v1), np.sqrt(v2)
    xc1 = X[:, :h] - m1[:, None]
    xc2 = X[:, h:] - m2[:, None]
    lag1 = (xc[:, :-1] * xc[:, 1:]).sum(1) / ((n - 1) * var + 1e-12)
    lag1a = (xc1[:, :-1] * xc1[:, 1:]).sum(1) / ((h - 1) * v1 + 1e-12)
    lag1b = (xc2[:, :-1] * xc2[:, 1:]).sum(1) / ((h - 1) * v2 + 1e-12)
    slope = (xc * t).sum(1) / tt
    r = xc - slope[:, None] * t
    sdr = np.sqrt((r * r).mean(1)) + 1e-9
    ar = np.abs(r)
    spike = np.abs(X[:, 1:-1] - (X[:, :-2] + X[:, 2:]) / 2.0).max(1) / sdg
    cum = np.cumsum(X, axis=1)
    tot = cum[:, -1]
    lv = np.zeros(m)
    for s in range(3, n - 3):
        mL = cum[:, s] / (s + 1.0)
        mR = (tot - cum[:, s]) / (n - 1.0 - s)
        lv = np.maximum(lv, np.abs(mL - mR))
    hi = np.arange(h)
    P1 = np.zeros((m, 8)); P2 = np.zeros((m, 8))
    for k in range(1, 9):
        w = 2.0 * math.pi * k / n
        c, sn = np.cos(w * hi), np.sin(w * hi)
        P1[:, k - 1] = (X[:, :h] @ c) ** 2 + (X[:, :h] @ sn) ** 2
        P2[:, k - 1] = (X[:, h:] @ c) ** 2 + (X[:, h:] @ sn) ** 2
    coh = (P1 * P2).sum(1) / (np.sqrt((P1 * P1).sum(1) * (P2 * P2).sum(1)) + 1e-30)
    P = np.zeros((m, 12))
    for k in range(1, 13):
        w = 2.0 * math.pi * k / n
        c, sn = np.cos(w * i), np.sin(w * i)
        P[:, k - 1] = (X @ c) ** 2 + (X @ sn) ** 2
    pk = P.argmax(1) + 1
    srt = np.sort(P, axis=1)
    pratio = srt[:, -2] / (srt[:, -1] + 1e-30)
    mask = np.abs(xc) > 3.0 * sd[:, None]
    cur = np.zeros(m); best = np.zeros(m)
    for j in range(n):
        cur = np.where(mask[:, j], cur + 1.0, 0.0)
        best = np.maximum(best, cur)
    F = np.stack([
        mean, sd, ax.max(1) / sdg, ax.mean(1) / sdg,
        np.abs(d1).max(1), np.abs(d1).mean(1), np.abs(d2).max(1), np.abs(d2).mean(1),
        np.abs(m1 - m2) / sdg, (sd2 + 1e-9) / (sd1 + 1e-9),
        lag1, lag1a, lag1b, np.abs(lag1a - lag1b),
        ar.max(1) / sdr, ar.mean(1) / sdr,
        spike, lv / sdg, coh, pk / 12.0, pratio, best,
        X.max(1), X.min(1),
    ], axis=1)
    return F


def fit(F, y, rng):
    mu = F.mean(0)
    s = F.std(0)
    s = np.where(s < 1e-9, 1.0, s)
    Z = (F - mu) / s
    W1 = rng.uniform(-1, 1, (D, H)) * math.sqrt(6.0 / D)
    b1 = np.zeros(H)
    W2 = rng.uniform(-1, 1, (H, NC)) * math.sqrt(6.0 / H)
    b2 = np.zeros(NC)
    params = [W1, b1, W2, b2]
    state = [(np.zeros_like(p), np.zeros_like(p)) for p in params]
    step = 0
    for _ in range(EPOCHS):
        order = rng.permutation(len(F))
        for st in range(0, len(F), BATCH):
            idx = order[st:st + BATCH]
            z, yy = Z[idx], y[idx]
            a = z @ W1 + b1
            hn = np.maximum(a, 0.0)
            lg = hn @ W2 + b2
            lg = lg - lg.max(1, keepdims=True)
            P = np.exp(lg)
            P /= P.sum(1, keepdims=True)
            P[np.arange(len(yy)), yy] -= 1.0
            g = P / len(yy)
            gh = (g @ W2.T) * (a > 0)
            grads = [z.T @ gh + L2 * W1, gh.sum(0), hn.T @ g + L2 * W2, g.sum(0)]
            step += 1
            for pi, (p, gr) in enumerate(zip(params, grads)):
                mo, vo = state[pi]
                mo *= 0.9; mo += 0.1 * gr
                vo *= 0.999; vo += 0.001 * gr * gr
                p -= LR * (mo / (1 - 0.9 ** step)) / (np.sqrt(vo / (1 - 0.999 ** step)) + 1e-8)
    return mu, s, W1, b1, W2, b2


def logits(F, p):
    mu, s, W1, b1, W2, b2 = p
    Z = (F - mu) / s
    hn = np.maximum(Z @ W1 + b1, 0.0)
    return hn @ W2 + b2


def main():
    card = json.load(open(sys.argv[1]))
    d = card["input"]["bytes"]
    Xb = np.frombuffer(b"".join(records(sys.argv[2])), dtype=np.uint8).reshape(-1, d)
    y = np.array([r[0] for r in records(sys.argv[3])], dtype=np.int64)
    X = Xb.astype(np.float64) * (8.0 / 255.0) - 4.0
    F = feats(X)
    cut = int(0.8 * len(F))
    pA = fit(F[:cut], y[:cut], np.random.default_rng(SEED))
    lg = logits(F[cut:], pA)
    margin = lg[:, 1] - lg[:, 0]
    best_t, best_acc = 0.0, -1.0
    for t in np.arange(-2.0, 2.0001, 0.05):
        acc = float(((margin > t).astype(np.int64) == y[cut:]).mean())
        if acc > best_acc:
            best_acc, best_t = acc, float(t)
    pF = fit(F, y, np.random.default_rng(SEED))
    mu, s, W1, b1, W2, b2 = pF
    b2 = b2.copy()
    b2[1] -= best_t
    out = struct.pack("<4i", MAGIC, D, H, NC)
    for arr in [mu, s, W1.reshape(-1), b1, W2.reshape(-1), b2]:
        out += arr.astype("<f4").tobytes()
    open(sys.argv[4], "wb").write(out)


if __name__ == "__main__":
    main()
```

```c
/* label-anommlp inference: ./infer weights.bin in.rec N
 * Reads the 24-feature MLP weights written by train.py (magic 0x314D4641), computes the same
 * analytic features per 64-byte window, runs the MLP, writes N one-byte class records.
 * Compile: gcc -O2 -std=c11 -ffp-contract=off */
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define DIN 24
#define PI 3.14159265358979323846

static double cosT[13][64], sinT[13][64];

static void init_trig(void) {
    for (int k = 1; k <= 12; k++)
        for (int i = 0; i < 64; i++) {
            double w = 2.0 * PI * k * i / 64.0;
            cosT[k][i] = cos(w);
            sinT[k][i] = sin(w);
        }
}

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

static void feats(const unsigned char *b, double *f) {
    double x[64], r[64], cum[64];
    for (int i = 0; i < 64; i++) x[i] = b[i] * (8.0 / 255.0) - 4.0;
    double mean = 0;
    for (int i = 0; i < 64; i++) mean += x[i];
    mean /= 64.0;
    double var = 0;
    for (int i = 0; i < 64; i++) { double d = x[i] - mean; var += d * d; }
    var /= 64.0;
    double sd = sqrt(var), sdg = sd + 1e-9;
    double maxdev = 0, madev = 0;
    for (int i = 0; i < 64; i++) {
        double a = fabs(x[i] - mean);
        if (a > maxdev) maxdev = a;
        madev += a;
    }
    madev /= 64.0;
    double maxd1 = 0, meand1 = 0;
    for (int i = 0; i < 63; i++) {
        double a = fabs(x[i + 1] - x[i]);
        if (a > maxd1) maxd1 = a;
        meand1 += a;
    }
    meand1 /= 63.0;
    double maxd2 = 0, meand2 = 0;
    for (int i = 0; i < 62; i++) {
        double a = fabs(x[i + 2] - x[i]);
        if (a > maxd2) maxd2 = a;
        meand2 += a;
    }
    meand2 /= 62.0;
    double m1 = 0;
    for (int i = 0; i < 32; i++) m1 += x[i];
    m1 /= 32.0;
    double v1 = 0;
    for (int i = 0; i < 32; i++) { double d = x[i] - m1; v1 += d * d; }
    v1 /= 32.0;
    double m2 = 0;
    for (int i = 32; i < 64; i++) m2 += x[i];
    m2 /= 32.0;
    double v2 = 0;
    for (int i = 32; i < 64; i++) { double d = x[i] - m2; v2 += d * d; }
    v2 /= 32.0;
    double s1 = 0;
    for (int i = 0; i < 63; i++) s1 += (x[i] - mean) * (x[i + 1] - mean);
    double lag1 = s1 / (63.0 * var + 1e-12);
    s1 = 0;
    for (int i = 0; i < 31; i++) s1 += (x[i] - m1) * (x[i + 1] - m1);
    double lag1a = s1 / (31.0 * v1 + 1e-12);
    s1 = 0;
    for (int i = 32; i < 63; i++) s1 += (x[i] - m2) * (x[i + 1] - m2);
    double lag1b = s1 / (31.0 * v2 + 1e-12);
    double slope = 0;
    for (int i = 0; i < 64; i++) slope += (i - 31.5) * (x[i] - mean);
    slope /= 21840.0;
    double vr = 0, rmax = 0, rmean = 0;
    for (int i = 0; i < 64; i++) {
        r[i] = (x[i] - mean) - slope * (i - 31.5);
        vr += r[i] * r[i];
    }
    vr /= 64.0;
    double sdr = sqrt(vr) + 1e-9;
    for (int i = 0; i < 64; i++) {
        double a = fabs(r[i]);
        if (a > rmax) rmax = a;
        rmean += a;
    }
    rmean /= 64.0;
    double spike = 0;
    for (int i = 1; i < 63; i++) {
        double a = fabs(x[i] - (x[i - 1] + x[i + 1]) / 2.0);
        if (a > spike) spike = a;
    }
    double c = 0;
    for (int i = 0; i < 64; i++) { c += x[i]; cum[i] = c; }
    double best = 0;
    for (int s = 3; s <= 60; s++) {
        double mL = cum[s] / (s + 1.0);
        double mR = (cum[63] - cum[s]) / (63.0 - s);
        double d = fabs(mL - mR);
        if (d > best) best = d;
    }
    double P1[8], P2[8], n1 = 0, n2 = 0, dd = 0;
    for (int k = 1; k <= 8; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < 32; i++) { re += x[i] * cosT[k][i]; im += x[i] * sinT[k][i]; }
        P1[k - 1] = re * re + im * im;
        re = 0; im = 0;
        for (int i = 32; i < 64; i++) { re += x[i] * cosT[k][i]; im += x[i] * sinT[k][i]; }
        P2[k - 1] = re * re + im * im;
    }
    for (int k = 0; k < 8; k++) {
        dd += P1[k] * P2[k];
        n1 += P1[k] * P1[k];
        n2 += P2[k] * P2[k];
    }
    double coh = dd / (sqrt(n1 * n2) + 1e-30);
    double top1 = -1.0, top2 = -1.0;
    int bk = 1;
    for (int k = 1; k <= 12; k++) {
        double re = 0, im = 0;
        for (int i = 0; i < 64; i++) { re += x[i] * cosT[k][i]; im += x[i] * sinT[k][i]; }
        double P = re * re + im * im;
        if (P > top1) { top2 = top1; top1 = P; bk = k; }
        else if (P > top2) top2 = P;
    }
    double thr = 3.0 * sd;
    double run = 0, bestrun = 0;
    for (int i = 0; i < 64; i++) {
        if (fabs(x[i] - mean) > thr) { run++; if (run > bestrun) bestrun = run; }
        else run = 0;
    }
    double xmax = x[0], xmin = x[0];
    for (int i = 1; i < 64; i++) {
        if (x[i] > xmax) xmax = x[i];
        if (x[i] < xmin) xmin = x[i];
    }
    f[0] = mean;                 f[1] = sd;
    f[2] = maxdev / sdg;         f[3] = madev / sdg;
    f[4] = maxd1;                f[5] = meand1;
    f[6] = maxd2;                f[7] = meand2;
    f[8] = fabs(m1 - m2) / sdg;  f[9] = (sqrt(v2) + 1e-9) / (sqrt(v1) +